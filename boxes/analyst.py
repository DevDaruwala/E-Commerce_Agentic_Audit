"""The thin pipeline (S6): ProductInput -> 5 neighbours -> analyst -> checks -> RiskAssessment.

Every box is a plain function with its own tests (tests/test_analyst.py). LangGraph only
connects them; LangChain makes the model calls.

  get_neighbours       the 5 closest LIBRARY alerts (never dev or test), without the brand
  build_system_prompt  role + codebook (17 definitions with example texts) + no-invention rule
  build_user_prompt    the candidate + "PAST CASES (evidence, not the answer)"
  check_assessment     the quote is in the description, the neighbour ids are among the 5
  build_graph          neighbours -> analyst -> checks -> END

Note on words: the data and the story say "risk type"; the form (boxes/schemas.py) still
calls the same thing "danger".
"""
import os
import re
from pathlib import Path
from typing import TypedDict

import yaml

from boxes.schemas import KNOWLEDGE, ProductInput, RiskAssessment

K = 5
CODEBOOK = KNOWLEDGE / "codebook_v1.yaml"

# The fields of a neighbour that Gemini sees. No brand (noise). alert_id lets it cite a case.
NEIGHBOUR_FIELDS = ("alert_id", "category", "product", "name", "description",
                    "risk_types", "risk_description", "law_names")

# Long texts are cut so that 5 neighbours and the codebook fit the 8,192-token window of the local model.
MAX_DESCRIPTION = 500
MAX_RISK_TEXT = 600
MAX_CANDIDATE = 1500

_library_cache: dict = {}


# ---------------------------------------------------------------------------
# Box 1: get_neighbours
# ---------------------------------------------------------------------------
def library_by_id() -> dict[int, dict]:
    """The library alerts, found by alert id. Read once. The library split only."""
    if "by_id" not in _library_cache:
        from boxes.probes import load_library
        _library_cache["by_id"] = {a["index"]: a for a in load_library()}
    return _library_cache["by_id"]


def neighbour_record(alert: dict) -> dict:
    """One library alert reduced to the fields Gemini may see (no brand)."""
    record = {"alert_id": int(alert["index"])}
    for field in NEIGHBOUR_FIELDS[1:]:
        record[field] = alert[field]
    return record


def get_neighbours(product: ProductInput, k: int = K, preset_ids: list[int] | None = None) -> list[dict]:
    """The k closest library alerts to this product, closest first.

    In:  a ProductInput (and, to reuse neighbours already found, their alert ids).
    Out: k dicts with alert_id, category, product, name, description, risk_types,
         risk_description, law_names.
    Same search as the vote: bge, text = category + product + description, cosine.
    """
    library = library_by_id()
    if preset_ids is None:
        from boxes.probes import BGE, V_PLAIN, library_vectors, top_k_neighbours
        from boxes.similar_alerts import TEXT_VERSIONS, embed_texts
        table, card_numbers, _ = library_vectors(V_PLAIN, BGE)
        sentence = TEXT_VERSIONS[V_PLAIN](product.model_dump())
        query = embed_texts([sentence], BGE)
        ids, _ = top_k_neighbours(query, table, card_numbers, k=k)
        preset_ids = [int(i) for i in ids[0]]
    return [neighbour_record(library[int(i)]) for i in preset_ids]


# ---------------------------------------------------------------------------
# Box 2: the promptbook
# ---------------------------------------------------------------------------
def _drop_dev_sentences(text: str) -> str:
    """Notes in the codebook may talk about dev alerts. The model must not read those."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return " ".join(s for s in sentences if not re.search(r"\bdev\b", s, re.IGNORECASE))


def _shorten(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def build_system_prompt(codebook_path: Path = CODEBOOK) -> str:
    """The standing job description: role, rules, the 17 risk types, the no-invention rule.

    Same text for every call. Built from the codebook file, so there is one source of truth.
    """
    with open(codebook_path) as f:
        book = yaml.safe_load(f)

    lines = [
        "You are a product-safety risk analyst for EU consumer products (EU Safety Gate alerts).",
        "You get ONE candidate product (category, product, description) and 5 PAST CASES: real "
        "alerts of similar products, with the risk types, risk text and laws the inspectors gave them.",
        "The past cases are evidence, not the answer. You never see the candidate's own inspector report.",
        "Say which risk types could apply to the candidate and back each one with proof.",
        "",
        "RULES",
    ]
    lines += [f"- {rule}" for rule in book["general_rules"]]
    lines += [
        "- NO INVENTION: only name a substance, part or defect if it appears in the candidate's description. "
        "If it appears only in a past case, say that similar past cases had it and what to check "
        "(for example: 'neighbour 123 was flagged for BMHCA, check the ingredient list'). "
        "Never write 'this product contains X' unless the description says so.",
        "- Proof for each risk type: evidence_type 'product' = exact words copied from the candidate's "
        "description, put in 'quote' (copy letter for letter). evidence_type 'pattern' = the alert_ids "
        "of the past cases that had this risk type, put in 'neighbour_ids' (only ids you were given).",
        "- If you have no proof for any risk type, answer status 'not_enough_information' with an empty list. "
        "Otherwise status 'ok'. List the most serious risk type first. Claim each risk type at most once.",
        "- 'laws': law names that fit this product, taken from the laws of the past cases. May be empty.",
        "- 'why': one or two plain sentences, like an inspector's risk note. "
        "'what_to_check': what a human should look at (for example 'ingredient list', 'pull test on the eyes').",
        f"- Never use the label {', '.join(book['excluded_labels'])}.",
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
        'Candidate: Toys | Plastic duck | "Yellow plastic duck with a squeaker. Sold online." '
        'Past cases 101 and 102 were both flagged Choking (the squeaker comes loose).',
        '{"status": "ok", "dangers": [{"danger": "Choking", "evidence_type": "pattern", "quote": null, '
        '"neighbour_ids": [101, 102], "laws": ["Toy Safety Directive"], '
        '"why": "Similar ducks had a squeaker that comes loose; a small child may choke on it.", '
        '"what_to_check": "pull test on the squeaker"}]}',
        'Every claim with "evidence_type": "pattern" MUST list neighbour_ids. '
        'Every claim with "evidence_type": "product" MUST have a quote. '
        'Nothing at all to go on: {"status": "not_enough_information", "dangers": []}',
    ]
    return "\n".join(lines)


def build_user_prompt(product: ProductInput, neighbours: list[dict]) -> str:
    """This call's task: the candidate and its past cases."""
    lines = [
        "CANDIDATE PRODUCT",
        f"Category: {product.category}",
        f"Product: {product.product}",
        f"Description: {_shorten(product.description, MAX_CANDIDATE)}",
        "",
        "PAST CASES (evidence, not the answer)",
    ]
    for n in neighbours:
        lines += [
            f"[alert_id {n['alert_id']}] {n['category']} | {n['product']} | {n['name']}",
            f"  Description: {_shorten(n['description'], MAX_DESCRIPTION)}",
            f"  Risk types: {'; '.join(n['risk_types'] or []) or '(none)'}",
            f"  Risk text: {_shorten(n['risk_description'], MAX_RISK_TEXT)}",
            f"  Laws: {'; '.join(n['law_names'] or []) or '(none)'}",
        ]
    lines += ["", "Answer for the CANDIDATE PRODUCT only."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Box 3: the checks that need the context
# ---------------------------------------------------------------------------
def _squash(text: str) -> str:
    return " ".join(text.split())


def check_assessment(assessment: RiskAssessment, product: ProductInput, neighbour_ids: set[int]) -> list[str]:
    """Problems the form cannot see. An empty list means all fine. It never raises.

    1. every 'product' quote must appear in the description (whitespace ignored, case counts)
    2. every neighbour id must be one of the neighbours given for this product
    """
    problems = []
    description = _squash(product.description)
    for claim in assessment.dangers:
        if claim.evidence_type == "product" and claim.quote and _squash(claim.quote) not in description:
            problems.append(f"{claim.danger}: quote not in the description: {claim.quote!r}")
        unknown = [i for i in claim.neighbour_ids if i not in neighbour_ids]
        if unknown:
            problems.append(f"{claim.danger}: neighbour ids not among the {len(neighbour_ids)} given: {unknown}")
    return problems


# ---------------------------------------------------------------------------
# Box 4: the graph
# ---------------------------------------------------------------------------
class PipelineState(TypedDict, total=False):
    product: ProductInput
    preset_ids: list[int] | None   # neighbours found earlier (same ones the vote used)
    neighbours: list[dict]
    reply: dict                    # LangChain's {"raw", "parsed", "parsing_error"}
    assessment: RiskAssessment | None
    error: str | None              # why there is no assessment
    problems: list[str]            # what check_assessment found


def build_graph(structured_llm, system_prompt: str | None = None):
    """neighbours -> analyst -> checks -> END.

    structured_llm: anything with .invoke(messages) that returns {"raw","parsed","parsing_error"}
    (a model's .with_structured_output(RiskAssessment, include_raw=True)). Tests pass a fake.
    """
    from langgraph.graph import END, StateGraph

    system = system_prompt or build_system_prompt()

    def neighbours_node(state: PipelineState) -> dict:
        return {"neighbours": get_neighbours(state["product"], preset_ids=state.get("preset_ids"))}

    def analyst_node(state: PipelineState) -> dict:
        messages = [("system", system), ("human", build_user_prompt(state["product"], state["neighbours"]))]
        reply = structured_llm.invoke(messages)
        parsed = reply.get("parsed")
        if parsed is None:
            return {"reply": reply, "assessment": None, "error": str(reply.get("parsing_error") or "no parsed output")}
        return {"reply": reply, "assessment": parsed, "error": None}

    def checks_node(state: PipelineState) -> dict:
        if state.get("assessment") is None:
            return {"problems": []}
        ids = {n["alert_id"] for n in state["neighbours"]}
        return {"problems": check_assessment(state["assessment"], state["product"], ids)}

    graph = StateGraph(PipelineState)
    graph.add_node("neighbours", neighbours_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("checks", checks_node)
    graph.set_entry_point("neighbours")
    graph.add_edge("neighbours", "analyst")
    graph.add_edge("analyst", "checks")
    graph.add_edge("checks", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# The two models
# ---------------------------------------------------------------------------
def make_qwen():
    """Local qwen2.5:7b through Ollama. Temperature 0, 8,192-token window."""
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="qwen2.5:7b", temperature=0, num_ctx=8192, num_predict=1500, keep_alive="60m")
    return llm.with_structured_output(RiskAssessment, include_raw=True)


def make_gemini():
    """Gemini. Key and model name come from .env. Temperature 0."""
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    extra = {}
    if os.environ.get("GEMINI_THINKING"):          # e.g. "low" or "minimal": less thinking, faster
        extra["thinking_level"] = os.environ["GEMINI_THINKING"]
    llm = ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], google_api_key=os.environ["GEMINI_API_KEY"],
                                 temperature=0, max_output_tokens=8192, max_retries=0, **extra)
    return llm.with_structured_output(RiskAssessment, include_raw=True)
