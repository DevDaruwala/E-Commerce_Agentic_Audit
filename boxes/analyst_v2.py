"""The S7 Block 3 pipeline: ProductInput -> 5 neighbours -> router -> (vote | LLM + checks + one retry) -> RiskAssessmentV2.

v1 (boxes/analyst.py) is not touched. This file reuses its neighbour search, its user prompt and its
small text helpers by import.

  route_after_neighbours  all 5 neighbours have the same risk types -> "vote", otherwise -> "llm"
  vote_node               the CODE fills the final form, no LLM call
  build_system_prompt_b   prompt B: quote the neighbour's cause, compare with the candidate, keep or drop
  split_pieces            the candidate description cut into numbered pieces [D1], [D2] ... (the LLM points at them)
  resolve_clues           the clue pairs {piece, risk_type} -> each risk type's description pieces
  hard_check              problems that need a retry (unknown sentence id, sentence from a neighbour without the risk
                          type, unknown piece id in a clue pair)
  repair                  what the code fixes itself and counts (duplicates, yes without proof, drops without proof);
                          it also fills neighbour_quote, candidate_quote, laws and evidence_type
  build_graph_v2          neighbours -> router -> vote | llm -> checks -> (retry once) -> finish

Words: the data and the story say "risk type"; the forms still call the same thing "danger".
"""
import logging
import re
import string
from collections import Counter
from pathlib import Path
from typing import TypedDict

import yaml

from boxes.analyst import (CODEBOOK, K, MAX_CANDIDATE, MAX_DESCRIPTION, MAX_RISK_TEXT, _drop_dev_sentences, _shorten,
                           _squash, get_neighbours)
from boxes.schemas import ProductInput, load_dangers, load_laws
from boxes.schemas_v2 import Clue, DangerClaimV2, DroppedV2, LLMAnswer, RiskAssessmentV2

log = logging.getLogger("analyst_v2")

# The fixed sentences the code writes when the vote route fills the form (no LLM involved).
VOTE_WHY = "All 5 similar past cases were flagged for this."
VOTE_MATCH_REASON = "All 5 past cases share this risk type."
VOTE_WHAT_TO_CHECK = "Compare the product with the 5 similar past cases."

# One retry at most: the first answer plus one more.
MAX_ATTEMPTS = 2


def empty_counts() -> dict:
    """The repair counts of one alert, all zero. Logged per alert.

    clue_ignored        a clue pair whose risk type is not in the neighbours' checklist was ignored
    merges              the same danger listed twice was merged
    yes_downgraded      match "yes" with no clue pair for that risk type was repaired to "partly"
    drop_undone         a dropped risk type with no clue pair (no proof) was moved back to dangers as "partly"
    retries             how many times the LLM was asked again (0 or 1)
    skipped             risk types in the 5 neighbours that are in neither dangers nor dropped
    """
    return {"clue_ignored": 0, "merges": 0, "yes_downgraded": 0, "drop_undone": 0, "retries": 0, "skipped": 0}


# ---------------------------------------------------------------------------
# Box 1: the router
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    """The sentences of a risk text (extra spaces squeezed), in order. The ONE splitter: the prompt numbers
    these sentences and the code looks them up again, so both must use this same function."""
    return [x for x in re.split(r"(?<=[.!?])\s+", _squash(text or "")) if x.strip()]


def first_sentence(text: str) -> str:
    """The first sentence of a text. Empty text gives an empty string."""
    parts = split_sentences(text)
    return parts[0] if parts else ""


# The description is cut at commas, " with ", " and " and sentence ends. Every piece is an exact piece of the text.
PIECE_SPLIT = re.compile(r",\s+|\s+with\s+|\s+and\s+", re.IGNORECASE)

# Text that never points to a danger. It is removed BEFORE the pieces are numbered, so it never gets a [D..] number.
# A short word list on purpose: add a pattern here when a new kind of noise shows up.
#   NOISE_SENTENCES  a whole sentence that starts like this is removed ("Product sold online, in particular via ...")
#   NOISE_PIECES     a piece that contains / starts like this is removed (ASINs, identification numbers, ...)
NOISE_SENTENCES = (
    r"^(the )?products? (is |are )?sold\b",          # Product sold online, in particular via Amazon, ASIN: B08...
    r"^sold (online|via|on|through)\b",              # Sold online.
)
NOISE_PIECES = (
    r"^(the )?products? (is |are )?sold\b",          # the same words inside a longer sentence
    r"^sold (online|via|on|through)\b",
    r"^in particular (via|on|through|at)\b",         # "in particular via Amazon."
    r"\bASIN\b",                                     # ASIN: B08JLK2WM9
    r"\bidentification number\b",
    r"\bunique identifier\b",
)
_NOISE_SENTENCE = re.compile("|".join(NOISE_SENTENCES), re.IGNORECASE)
_NOISE_PIECE = re.compile("|".join(NOISE_PIECES), re.IGNORECASE)
PIECE_ID = re.compile(r"^\[?\s*[Dd]\s*(\d+)\s*\]?$")


def split_pieces(description: str) -> list[str]:
    """The candidate description as numbered pieces: D1 is the first piece, D2 the second ...

    First cut into sentences, then every sentence at commas, " with " and " and ". The cut words themselves are
    not part of a piece. Noise (see NOISE_SENTENCES / NOISE_PIECES) is removed first, so the numbers start at the
    first useful piece. The prompt shows the pieces as [D1], [D2] and the code looks them up again with this
    same function."""
    pieces = []
    for sentence in split_sentences(description):
        if _NOISE_SENTENCE.search(sentence):
            continue
        pieces += [x.strip() for x in PIECE_SPLIT.split(sentence)
                   if x.strip() and not _NOISE_PIECE.search(x.strip())]
    return pieces


def normalise_piece_ids(ids: list[str], pieces: list[str]) -> tuple[list[str], list[str]]:
    """(clean ids like ["D2", "D3"] without repeats, in the order given; the ids that do not exist).

    Brackets and small d are tolerated ("[d2]" -> "D2"). Unknown means: not written like D2, or no such piece."""
    clean, unknown = [], []
    for raw in ids:
        found = PIECE_ID.match(str(raw).strip())
        number = int(found.group(1)) if found else 0
        if 1 <= number <= len(pieces):
            if f"D{number}" not in clean:
                clean.append(f"D{number}")
        else:
            unknown.append(str(raw))
    return clean, unknown


def pieces_text(ids: list[str], pieces: list[str]) -> str:
    """The exact words of these pieces (ids must be clean), joined with ' ... '."""
    return " ... ".join(pieces[int(i[1:]) - 1] for i in ids)


def resolve_clues(clues: list[Clue], pieces: list[str],
                  neighbours: list[dict]) -> tuple[dict[str, list[str]], list[Clue], int]:
    """Turn the LLM's clue pairs into what the code needs.

    Returns (piece ids per risk type, the clean pairs that were used, how many pairs were ignored).
    A pair is IGNORED when its risk type is not in the neighbours' checklist (it is counted, not an error).
    Piece ids are cleaned ("[d2]" -> "D2"), repeats are removed, ids per risk type are in description order.
    Only called after hard_check passed, so every piece id exists.
    """
    allowed = set(checklist(neighbours))
    by_risk: dict[str, list[str]] = {}
    used: list[Clue] = []
    ignored = 0
    for clue in clues:
        ids, _ = normalise_piece_ids([clue.piece], pieces)
        if clue.risk_type not in allowed:
            ignored += 1
            continue
        pair = Clue(piece=ids[0], risk_type=clue.risk_type)
        if pair not in used:
            used.append(pair)
        if ids[0] not in by_risk.setdefault(clue.risk_type, []):
            by_risk[clue.risk_type].append(ids[0])
    for risk in by_risk:
        by_risk[risk].sort(key=lambda i: int(i[1:]))
    return by_risk, used, ignored


# A sentence id is the neighbour's alert id, a dash and the sentence number: "774-2". Brackets are tolerated.
SENTENCE_ID = re.compile(r"^\[?\s*(\d+)\s*-\s*(\d+)\s*\]?$")


def resolve_sentence(sentence_id: str, neighbours: list[dict]) -> tuple[dict | None, str, str | None]:
    """Look up a sentence id. Returns (neighbour, exact sentence, error). The error is None when all is fine."""
    found = SENTENCE_ID.match((sentence_id or "").strip())
    if not found:
        return None, "", f"neighbour_sentence_id {sentence_id!r} is not written like 774-2 (alert id, dash, sentence number)"
    alert_id, number = int(found.group(1)), int(found.group(2))
    owner = next((n for n in neighbours if n["alert_id"] == alert_id), None)
    if owner is None:
        return None, "", f"neighbour_sentence_id {sentence_id!r}: alert {alert_id} is not one of the past cases"
    sentences = split_sentences(owner["risk_description"])
    if not 1 <= number <= len(sentences):
        return owner, "", (f"neighbour_sentence_id {sentence_id!r}: alert {alert_id} has sentences 1 to {len(sentences)}, "
                           f"not {number}")
    return owner, sentences[number - 1], None


def route_after_neighbours(state: dict) -> str:
    """Decide the route: "vote" (no LLM call) or "llm".

    "vote" only when ALL of these hold:
      - there are 5 neighbours and every one has the same SET of risk types (order does not matter),
      - that set is not empty and every type in it is one of the allowed labels (no "Other"),
      - the closest neighbour has a risk text to quote.
    Any disagreement, even 4 against 1, goes to the LLM.
    """
    neighbours = state["neighbours"]
    if len(neighbours) != K:
        return "llm"
    sets = {frozenset(n["risk_types"] or []) for n in neighbours}
    if len(sets) != 1:
        return "llm"
    agreed = next(iter(sets))
    if not agreed or not agreed <= set(load_dangers()):
        return "llm"
    if not first_sentence(neighbours[0]["risk_description"]):
        return "llm"
    return "vote"


def laws_from(neighbours: list[dict]) -> list[str]:
    """Law names of these neighbours, most common first, only names from the closed list.

    A PLACEHOLDER until the S8 rulebook: the LLM does not write laws in S7. Ties keep the order of the list
    (closest neighbour first).
    """
    allowed = set(load_laws())
    counts = Counter(law for n in neighbours for law in (n["law_names"] or []) if law in allowed)
    return [law for law, _ in counts.most_common()]


def vote_answer(neighbours: list[dict]) -> RiskAssessmentV2:
    """The final form for the vote route. Every field is filled by the CODE from the neighbours."""
    closest = neighbours[0]
    laws = laws_from(neighbours)
    quote = first_sentence(closest["risk_description"])
    claims = [
        DangerClaimV2(danger=danger, neighbour_ids=[n["alert_id"] for n in neighbours],
                      neighbour_sentence_id=f"{closest['alert_id']}-1", neighbour_quote=quote,
                      candidate_piece_ids=[], candidate_quote="", match="yes",
                      match_reason=VOTE_MATCH_REASON, laws=laws, why=VOTE_WHY,
                      what_to_check=VOTE_WHAT_TO_CHECK, evidence_type="pattern")
        for danger in (closest["risk_types"] or [])
    ]
    return RiskAssessmentV2(status="ok", decided_by="vote", dangers=claims, dropped=[])


# ---------------------------------------------------------------------------
# Box 2: prompt B
# ---------------------------------------------------------------------------
def checklist(neighbours: list[dict]) -> list[str]:
    """Every risk type present in the neighbours (closest neighbour first), except "Other" / unknown labels."""
    allowed = set(load_dangers())
    found = [t for n in neighbours for t in (n["risk_types"] or []) if t in allowed]
    return list(dict.fromkeys(found))


def build_user_prompt_b(product: ProductInput, neighbours: list[dict]) -> str:
    """The candidate with its description in numbered pieces [D1], the PAST CASES with every risk-text sentence
    numbered like [774-2], and the checklist.

    The LLM writes only ids; the code finds the exact words again (split_pieces, split_sentences).
    Long texts are cut for the prompt (the first piece / sentence is always shown); the ids stay the same.
    """
    lines = [
        "CANDIDATE PRODUCT",
        f"Category: {product.category}",
        f"Product: {product.product}",
        "Description, one numbered piece per line:",
    ]
    used = 0
    for number, piece in enumerate(split_pieces(product.description), start=1):
        if used and used + len(piece) > MAX_CANDIDATE:
            break
        lines.append(f"  [D{number}] {piece}")
        used += len(piece)
    if not used:
        lines.append("  (no usable description pieces: leave product_clues empty)")
    lines += ["", "PAST CASES (evidence, not the answer)"]
    for n in neighbours:
        lines += [
            f"[alert_id {n['alert_id']}] {n['category']} | {n['product']} | {n['name']}",
            f"  Description: {_shorten(n['description'], MAX_DESCRIPTION)}",
            f"  Risk types: {'; '.join(n['risk_types'] or []) or '(none)'}",
            "  Risk text, one numbered sentence per line:",
        ]
        used = 0
        for number, sentence in enumerate(split_sentences(n["risk_description"]), start=1):
            if used and used + len(sentence) > MAX_RISK_TEXT:
                break
            lines.append(f"    [{n['alert_id']}-{number}] {sentence}")
            used += len(sentence)
        lines.append(f"  Laws: {'; '.join(n['law_names'] or []) or '(none)'}")
    todo = ", ".join(checklist(neighbours))
    lines += ["", "Answer for the CANDIDATE PRODUCT only.",
              f"Check each of these: {todo}. Each must appear in dangers or dropped."]
    return "\n".join(lines)


def build_system_prompt_b(codebook_path: Path = CODEBOOK) -> str:
    """The standing job description for the LLM route: role, rules, the 17 risk types, the three steps."""
    with open(codebook_path) as f:
        book = yaml.safe_load(f)

    lines = [
        "You are a product-safety risk analyst for EU consumer products (EU Safety Gate alerts).",
        "You get ONE candidate product (category, product, description) and 5 PAST CASES: real "
        "alerts of similar products, with the risk types, risk text and laws the inspectors gave them.",
        "The past cases are evidence, not the answer. You never see the candidate's own inspector report.",
        "",
        "RULES",
    ]
    lines += [f"- {rule}" for rule in book["general_rules"]]
    lines += [
        "- NO INVENTION: only name a substance, part or defect if it appears in the candidate's description. "
        "If it appears only in a past case, say that similar past cases had it and what to check. "
        "Never write 'this product contains X' unless the description says so.",
        f"- Never use the label {', '.join(book['excluded_labels'])}.",
        "",
        "YOUR TASK.",
        "  FIRST read the product. The description comes in numbered pieces like [D1], [D2]. In 'product_clues' "
        "write one pair for every piece that says something about a risk type: {\"piece\": \"D2\", \"risk_type\": "
        "\"Choking\"}. The piece either points to that risk type or shows that its cause cannot apply. Give the "
        "ONE risk type the piece is about (a name from the 'Check each of these' list); a piece may appear in "
        "several pairs, one per risk type. product_clues may be empty. Never copy words: you only point with ids.",
        "  THEN go through every risk type that appears in at least one past case (the list is at the end of "
        "the user message). Do it one risk type at a time. For each one:",
        "  a) Read ONLY the past cases that have this risk type. Find the CAUSE (what goes wrong) in their Risk "
        "texts. Pick ONE sentence from ONE past case: the one whose cause fits the candidate best (if two fit "
        "equally, take the one that comes first in the list, the closest). Every sentence has an id like 774-2. "
        "Write ONLY that id in 'neighbour_sentence_id' (for example \"774-2\"). Do NOT copy the sentence: the "
        "program does that. The sentence must come from a past case that has this risk type. In 'neighbour_ids' "
        "you may list all the past cases that have this risk type (only ids you were given).",
        "  b) Check whether the candidate shares that cause. If a description piece points to it, you MUST have "
        "written a pair for it in 'product_clues' (the program takes the pieces of each risk type from your pairs).",
        "  c) Decide. KEEP it in 'dangers' with match 'yes' (the description clearly shows the cause AND you "
        "wrote a product_clues pair for this risk type; no pair means no 'yes') or "
        "'partly' (the cause is possible but the description does not say). Or DROP it into 'dropped' "
        "with a 'drop_reason'.",
        "",
        "THE DROP RULE",
        "- Drop ONLY when the description shows that the cause cannot apply (for example the past cause is a "
        "battery fault and the description says 'no batteries').",
        "- A drop needs PROOF: a product_clues pair for the dropped risk type whose piece shows the cause cannot "
        "apply (for example the piece \"No batteries\" paired with Electric shock). No pair, no drop: the program "
        "will put the risk type back as 'partly'.",
        "- NOT MENTIONED is NOT a reason to drop. If the description simply says nothing about the cause, "
        "KEEP the risk type with match 'partly'.",
        "",
        "OTHER RULES",
        "- Never list the same risk type twice. Merge into one entry.",
        "- Every text field ('match_reason', 'why', 'what_to_check', 'drop_reason') is ONE short sentence.",
        "- Put the strongest first: all match 'yes' entries before the 'partly' ones.",
        "- In 'match_reason' and 'why', describe the product only with words from its description or from the "
        "neighbour_quote. Do not add details about the product that are in neither.",
        "- Do not write laws: the program fills them in.",
        "- Use the risk type names exactly as written below.",
        "",
        f"THE {len(book['labels'])} RISK TYPES (use these names exactly)",
    ]
    for label in book["labels"]:
        lines.append(f"* {label['name']}: {' '.join(label['definition'].split())}")
        if label.get("counts"):
            lines.append(f"  Counts: {' '.join(label['counts'].split())}")
        if label.get("does_not_count"):
            lines.append(f"  Does not count: {' '.join(label['does_not_count'].split())}")
        if label.get("often_paired_with"):
            lines.append(f"  Often together with: {', '.join(label['often_paired_with'])}")
        if label.get("note"):
            note = _drop_dev_sentences(label["note"])
            if note:
                lines.append(f"  Note: {note}")
        for example in label.get("examples", []):
            lines.append(f"  Example: {example['text']}")
    lines += [
        "",
        "FORMAT EXAMPLE (made-up product and ids; use your own product and the real alert_ids you were given)",
        'Candidate: Toys | Plastic duck. Description pieces: [D1] Yellow plastic duck  [D2] a squeaker.  '
        '[D3] No batteries.  [D4] Sold online. '
        'Past case 102 (Electric shock), sentence 102-2: "The battery cover can be opened without a tool."',
        '{"product_clues": [{"piece": "D2", "risk_type": "Choking"}, {"piece": "D3", "risk_type": "Electric shock"}], '
        '"dangers": [{"danger": "Choking", "neighbour_ids": [101], "neighbour_sentence_id": "101-1", '
        '"match": "yes", '
        '"match_reason": "The duck has the same squeaker.", '
        '"why": "A loose squeaker can be swallowed by a small child.", "what_to_check": "pull test on the squeaker"}], '
        '"dropped": [{"danger": "Electric shock", "neighbour_ids": [102], "neighbour_sentence_id": "102-2", '

        '"drop_reason": "The duck has no batteries, so a battery cover cannot be the cause."}]}',
        'Nothing at all to keep: {"product_clues": [], "dangers": [], "dropped": [...]}. Do NOT write status, decided_by, '
        'neighbour_quote, candidate_quote, evidence_type or laws: the program fills those.',
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Box 3: the checks (no LLM)
# ---------------------------------------------------------------------------
# What the code writes when it puts a dropped risk type back (the LLM wrote no such texts for a drop).
UNDONE_MATCH_REASON = "The description gives no proof that this cause cannot apply."
UNDONE_WHY = "Similar past cases had this risk type and nothing in the description rules it out."
UNDONE_WHAT_TO_CHECK = "Compare the product with the past case that had this risk type."


def hard_check(answer: LLMAnswer, product: ProductInput, neighbours: list[dict]) -> list[str]:
    """Problems that need a retry. An empty list means all fine. It never raises.

    1. every piece id in a product_clues pair must be a piece of the description (D1 ... Dn)
    For every kept and dropped risk type:
    2. every neighbour id in neighbour_ids must be one of the neighbours given
    3. neighbour_sentence_id must exist (written like 774-2, a given neighbour, a sentence number that exists)
    4. the sentence must come from a neighbour that HAS this risk type
    The messages say exactly what failed, because they are sent back to the LLM on the retry.
    """
    given = {n["alert_id"] for n in neighbours}
    pieces = split_pieces(product.description)
    problems = []

    # The clue pairs the LLM wrote first (a pair is checked by its piece id).
    _, unknown_clues = normalise_piece_ids([c.piece for c in answer.product_clues], pieces)
    if unknown_clues:
        have = f"The description has pieces D1 to D{len(pieces)}." if pieces else "The description has no pieces."
        problems.append(f"product_clues: unknown piece ids {unknown_clues}. {have}")

    for item in [*answer.dangers, *answer.dropped]:
        unknown = [i for i in item.neighbour_ids if i not in given]
        if unknown:
            problems.append(f"{item.danger}: neighbour ids not among the {len(given)} given: {unknown}")
            continue
        owner, _, error = resolve_sentence(item.neighbour_sentence_id, neighbours)
        if error:
            problems.append(f"{item.danger}: {error}. Use a sentence id from the PAST CASES list.")
        elif item.danger not in (owner["risk_types"] or []):
            problems.append(f"{item.danger}: neighbour_sentence_id {item.neighbour_sentence_id!r} is from alert "
                            f"{owner['alert_id']}, which does not have the risk type {item.danger}. "
                            f"Use a sentence from a past case that has {item.danger}.")
    return problems


def count_skipped(answer: LLMAnswer, neighbours: list[dict]) -> list[str]:
    """Risk types present in the 5 neighbours but in neither 'dangers' nor 'dropped'. Counted, never retried.

    Only allowed labels count ("Other" cannot be answered, so it is never "skipped").
    """
    allowed = set(load_dangers())
    seen = {t for n in neighbours for t in (n["risk_types"] or []) if t in allowed}
    answered = {item.danger for item in [*answer.dangers, *answer.dropped]}
    return sorted(seen - answered)


def _filled(item, clue_ids: list[str], pieces: list[str], neighbours: list[dict]) -> dict:
    """The item as a dict with everything the code fills in: the exact neighbour_quote (and the sentence's
    neighbour added to neighbour_ids), candidate_piece_ids from the clue pairs of this risk type, and the exact
    candidate_quote of those pieces.

    Only called after hard_check passed, so every id is known to be good."""
    data = item.model_dump()
    owner, sentence, _ = resolve_sentence(data["neighbour_sentence_id"], neighbours)
    data["neighbour_quote"] = sentence
    if owner["alert_id"] not in data["neighbour_ids"]:
        data["neighbour_ids"] = [*data["neighbour_ids"], owner["alert_id"]]
    data["candidate_piece_ids"] = list(clue_ids)
    data["candidate_quote"] = pieces_text(clue_ids, pieces)
    return data


def repair(answer: LLMAnswer, product: ProductInput,
           neighbours: list[dict]) -> tuple[list[DangerClaimV2], list[DroppedV2], dict]:
    """What the code fills in and fixes by itself, with a count of every repair.

    - the clue pairs become each risk type's candidate_piece_ids; a pair whose risk type is not in the
      neighbours' checklist is ignored                                               -> clue_ignored
    - neighbour_quote is filled with the exact sentence the sentence id points to
    - candidate_quote is filled with the exact description pieces of the clue pairs
    - match "yes" with no clue pair for that risk type -> "partly" (no proof, no "yes") -> yes_downgraded
    - evidence_type is filled: pieces given -> "product", none -> "pattern"
    - the same danger twice is merged into one                                       -> merges
      (ids are joined, the stronger match wins, the first entry's texts stay)
    - a dropped risk type with no clue pair is moved back to the kept list
      as "partly" (no proof, no drop)                                                -> drop_undone
    - laws are filled from the cited neighbours that have the danger (placeholder until S8)
    Returns (kept claims, dropped, counts).
    """
    counts = empty_counts()
    pieces = split_pieces(product.description)
    clue_ids, _, counts["clue_ignored"] = resolve_clues(answer.product_clues, pieces, neighbours)

    # Step 1: fill the quotes, and downgrade "yes" that has no clue piece to stand on.
    cleaned = []
    for item in answer.dangers:
        data = _filled(item, clue_ids.get(item.danger, []), pieces, neighbours)
        if data["match"] == "yes" and not data["candidate_piece_ids"]:
            data["match"] = "partly"                       # no proof, no "yes"
            counts["yes_downgraded"] += 1
        cleaned.append(data)

    # Step 2: merge the same danger into one entry (keep the order of first appearance).
    merged: dict[str, dict] = {}
    for data in cleaned:
        first = merged.get(data["danger"])
        if first is None:
            merged[data["danger"]] = data
            continue
        counts["merges"] += 1
        first["neighbour_ids"] = list(dict.fromkeys(first["neighbour_ids"] + data["neighbour_ids"]))
        if data["match"] == "yes":
            first["match"] = "yes"

    # Step 3: a drop needs proof from the description. No clue pair -> back to the kept list as "partly".
    kept_dropped = []
    for item in answer.dropped:
        data = _filled(item, clue_ids.get(item.danger, []), pieces, neighbours)
        if data["candidate_piece_ids"]:
            kept_dropped.append(data)
            continue
        counts["drop_undone"] += 1
        if data["danger"] in merged:                       # already kept: nothing to move back
            continue
        merged[data["danger"]] = {
            "danger": data["danger"], "neighbour_ids": data["neighbour_ids"],
            "neighbour_sentence_id": data["neighbour_sentence_id"], "neighbour_quote": data["neighbour_quote"],
            "candidate_piece_ids": [], "candidate_quote": "", "match": "partly",
            "match_reason": UNDONE_MATCH_REASON, "why": UNDONE_WHY, "what_to_check": UNDONE_WHAT_TO_CHECK}

    # Step 4: fill evidence_type and laws, and build the final claims.
    by_id = {n["alert_id"]: n for n in neighbours}
    claims = []
    for d in merged.values():
        owners = [by_id[i] for i in d["neighbour_ids"] if i in by_id and d["danger"] in (by_id[i]["risk_types"] or [])]
        claims.append(DangerClaimV2(**d, laws=laws_from(owners),
                                    evidence_type="product" if d["candidate_piece_ids"] else "pattern"))
    return claims, [DroppedV2(**d) for d in kept_dropped], counts


def llm_assessment(answer: LLMAnswer, product: ProductInput, neighbours: list[dict]) -> tuple[RiskAssessmentV2, dict]:
    """The final form for the LLM route: repaired claims plus the code-filled status and decided_by.

    The kept dangers are sorted: match "yes" before "partly", otherwise the LLM's order (a stable sort).
    So the FIRST danger is the strongest one: the scorecard's "one guess".
    """
    claims, dropped, counts = repair(answer, product, neighbours)
    claims.sort(key=lambda claim: claim.match != "yes")      # False (yes) sorts before True (partly)
    _, used_clues, _ = resolve_clues(answer.product_clues, split_pieces(product.description), neighbours)
    status = "ok" if claims else "not_enough_information"
    return RiskAssessmentV2(status=status, decided_by="llm", product_clues=used_clues, dangers=claims,
                            dropped=dropped), counts


# ---------------------------------------------------------------------------
# Box 4: the graph
# ---------------------------------------------------------------------------
class PipelineStateV2(TypedDict, total=False):
    product: ProductInput
    alert_id: int | None            # only used in the log line
    preset_ids: list[int] | None    # neighbours found earlier
    neighbours: list[dict]
    answer: LLMAnswer | None        # what the LLM filled in (None if it failed)
    attempts: int                   # LLM calls so far (1 = first try, 2 = after the retry)
    last_error: str | None          # the exact error message to send back on the retry
    assessment: RiskAssessmentV2 | None
    error: str | None               # why there is no assessment (failed)
    repairs: dict                   # see empty_counts()


def build_graph_v2(structured_llm, system_prompt: str | None = None):
    """neighbours -> router -> vote | (llm -> checks -> retry once) -> finish.

    structured_llm: anything with .invoke(messages) that returns {"raw", "parsed", "parsing_error"}
    (a model's .with_structured_output(LLMAnswer, include_raw=True)). Tests pass a fake.
    """
    from langgraph.graph import END, StateGraph

    system = system_prompt or build_system_prompt_b()

    def neighbours_node(state: PipelineStateV2) -> dict:
        return {"neighbours": get_neighbours(state["product"], preset_ids=state.get("preset_ids"))}

    def vote_node(state: PipelineStateV2) -> dict:
        # No LLM call on this route: the code fills the whole form.
        counts = empty_counts()
        log.info("alert %s: decided_by=vote repairs=%s", state.get("alert_id"), counts)
        return {"assessment": vote_answer(state["neighbours"]), "error": None, "repairs": counts}

    def llm_node(state: PipelineStateV2) -> dict:
        messages = [("system", system), ("human", build_user_prompt_b(state["product"], state["neighbours"]))]
        if state.get("last_error"):
            # The retry: the same task plus the exact error message.
            messages.append(("human", "Your last answer was rejected. The exact error: "
                                      f"{state['last_error']}\nAnswer again for the same candidate and fix this."))
        reply = structured_llm.invoke(messages)
        attempts = state.get("attempts", 0) + 1
        parsed = reply.get("parsed")
        if parsed is None:
            return {"answer": None, "attempts": attempts,
                    "last_error": str(reply.get("parsing_error") or "no parsed output")}
        return {"answer": parsed, "attempts": attempts, "last_error": None}

    def checks_node(state: PipelineStateV2) -> dict:
        if state.get("answer") is None:
            return {}                       # the parsing error is already in last_error
        problems = hard_check(state["answer"], state["product"], state["neighbours"])
        return {"last_error": "; ".join(problems) if problems else None}

    def finish_node(state: PipelineStateV2) -> dict:
        assessment, counts = llm_assessment(state["answer"], state["product"], state["neighbours"])
        counts["retries"] = state["attempts"] - 1
        # Risk types the neighbours have that the LLM neither kept nor dropped: counted and logged, no retry.
        skipped = count_skipped(state["answer"], state["neighbours"])
        counts["skipped"] = len(skipped)
        log.info("alert %s: decided_by=llm repairs=%s skipped_dangers=%s", state.get("alert_id"), counts, skipped)
        return {"assessment": assessment, "error": None, "repairs": counts}

    def fail_node(state: PipelineStateV2) -> dict:
        counts = empty_counts() | {"retries": state["attempts"] - 1}
        log.info("alert %s: FAILED after %s attempts: %s", state.get("alert_id"), state["attempts"], state["last_error"])
        return {"assessment": None, "error": state["last_error"], "repairs": counts}

    def after_checks(state: PipelineStateV2) -> str:
        if state.get("last_error") is None:
            return "finish"
        # Broken: back to the LLM once; after the second try it is recorded as failed.
        return "llm" if state["attempts"] < MAX_ATTEMPTS else "fail"

    graph = StateGraph(PipelineStateV2)
    for name, node in [("neighbours", neighbours_node), ("vote", vote_node), ("llm", llm_node),
                       ("checks", checks_node), ("finish", finish_node), ("fail", fail_node)]:
        graph.add_node(name, node)
    graph.set_entry_point("neighbours")
    graph.add_conditional_edges("neighbours", route_after_neighbours, {"vote": "vote", "llm": "llm"})
    graph.add_edge("vote", END)
    graph.add_edge("llm", "checks")
    graph.add_conditional_edges("checks", after_checks, {"finish": "finish", "llm": "llm", "fail": "fail"})
    graph.add_edge("finish", END)
    graph.add_edge("fail", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# The two models (they fill in LLMAnswer, never the final form)
# ---------------------------------------------------------------------------
def make_qwen_v2(model: str = "qwen2.5:7b", thinking: bool | None = None):
    """A local qwen through Ollama. Temperature 0, 8,192-token window.

    model:    "qwen2.5:7b" (default) or "qwen3:8b".
    thinking: None = the model's default (qwen2.5 has no thinking mode); False = thinking OFF (use for qwen3).
    """
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model=model, temperature=0, num_ctx=8192, num_predict=2000, keep_alive="60m", reasoning=thinking)
    return llm.with_structured_output(LLMAnswer, include_raw=True)


def make_gemini_v2():
    """Gemini. Key and model name come from .env. Temperature 0."""
    import os

    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    extra = {}
    if os.environ.get("GEMINI_THINKING"):
        extra["thinking_level"] = os.environ["GEMINI_THINKING"]
    llm = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], google_api_key=os.environ["GEMINI_API_KEY"],
                                 temperature=0, max_output_tokens=8192, max_retries=0, **extra)
    return llm.with_structured_output(LLMAnswer, include_raw=True)


def make_agentrouter_v2():
    """A big model through AgentRouter (OpenAI-compatible). Key and model name come from .env. Temperature 0.

    Needs AGENTROUTER_API_KEY and AGENTROUTER_MODEL. The key is read here and never printed or logged.
    Structured output uses function calling (the form works through most OpenAI-compatible routers).
    """
    import os

    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    llm = ChatOpenAI(base_url="https://agentrouter.org/v1", api_key=os.environ["AGENTROUTER_API_KEY"],
                     model=os.environ["AGENTROUTER_MODEL"], temperature=0)
    return llm.with_structured_output(LLMAnswer, include_raw=True, method="function_calling")
