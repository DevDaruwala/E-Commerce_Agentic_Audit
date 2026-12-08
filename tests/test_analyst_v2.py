"""Tests for the S7 Block 3 pipeline: router, vote route, prompt B, sentence ids, checks, repairs and the one retry.

The model is always a fake, so nothing here calls qwen or Gemini.
"""
import logging

import pytest

from boxes.analyst_v2 import (build_graph_v2, build_system_prompt_b, build_user_prompt_b, checklist, count_skipped,
                              first_sentence, hard_check, laws_from, llm_assessment, normalise_piece_ids, pieces_text, repair, resolve_clues,
                              resolve_sentence, route_after_neighbours, split_pieces, split_sentences, vote_answer)
from boxes.schemas import ProductInput, load_dangers
from boxes.schemas_v2 import Clue, LLMAnswer, LLMDanger, LLMDropped

DESCRIPTION = "Set consisting of a toy dinosaur with glued-on eyes and a charging cable. Size of toy dinosaur: 32 cm."
DINO = ProductInput(category="Toys", product="Soft toy", description=DESCRIPTION)
IDS = [2728, 6435, 11380, 1665, 123]   # the dinosaur's real library neighbours: 1 Cuts + 4 Choking (a split)

# Real sentences of those neighbours (ids are alert id, dash, sentence number).
# The description cut into pieces: D1 "Set consisting of a toy dinosaur", D2 "glued-on eyes", D3 "a charging cable.",
# D4 "Size of toy dinosaur: 32 cm."
CUTS_ID = "2728-1"         # "The dinosaur's tail has rough edges which can cause cuts to a child."
CUTS_SENTENCE = "The dinosaur's tail has rough edges which can cause cuts to a child."
CHOKING_ID = "11380-1"     # "Small parts can easily detach (plastic eye)."
CHOKING_SENTENCE = "Small parts can easily detach (plastic eye)."
ZERO = {"clue_ignored": 0, "merges": 0, "yes_downgraded": 0, "drop_undone": 0, "retries": 0, "skipped": 0}


def clue(piece, risk_type):
    """One clue pair: a description piece and the ONE risk type it is about."""
    return Clue(piece=piece, risk_type=risk_type)


EYES = [clue("D2", "Choking")]            # the piece "glued-on eyes" points to Choking
CABLE = [clue("D3", "Cuts")]              # the piece "a charging cable." is the proof for dropping Cuts


def neighbour(alert_id, types, risk="First cause sentence. Second sentence.", laws=("Toy Safety Directive",)):
    """A made-up neighbour dict with the fields the router and the vote route read."""
    return {"alert_id": alert_id, "risk_types": list(types), "risk_description": risk, "law_names": list(laws)}


def five(types, **kw):
    """Five neighbours that all have the same risk types."""
    return [neighbour(i, types, **kw) for i in range(1, 6)]


def danger(**changes):
    """One good LLMDanger for the dinosaur (Choking, from neighbour 11380)."""
    fields = dict(danger="Choking", neighbour_ids=[11380], neighbour_sentence_id=CHOKING_ID,
                  match="yes", match_reason="Same kind of eyes.",
                  why="Eyes can come off.", what_to_check="pull test")
    fields.update(changes)
    return LLMDanger(**fields)


def cuts(**changes):
    """A Cuts entry (from neighbour 2728) that is KEPT as partly."""
    return danger(**{"danger": "Cuts", "neighbour_ids": [2728], "neighbour_sentence_id": CUTS_ID,
                     "match": "partly", **changes})


def dropped(**changes):
    """A Cuts entry that is DROPPED, with real proof from the description."""
    fields = dict(danger="Cuts", neighbour_ids=[2728], neighbour_sentence_id=CUTS_ID,
                  drop_reason="The description shows no sharp edges.")
    fields.update(changes)
    return LLMDropped(**fields)


class SeqLLM:
    """A fake model that gives its replies one after the other and remembers every call."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


def good(answer):
    return {"raw": None, "parsed": answer, "parsing_error": None}


def broken(message="not valid JSON"):
    return {"raw": None, "parsed": None, "parsing_error": ValueError(message)}


def run(llm):
    """Run the whole graph on the dinosaur with its real (split) neighbours."""
    return build_graph_v2(llm).invoke({"product": DINO, "preset_ids": IDS, "alert_id": 12094})


def real_neighbours():
    from boxes.analyst import get_neighbours
    return get_neighbours(DINO, preset_ids=IDS)


def repair_(answer):
    """repair() with the dinosaur's real neighbours."""
    return repair(answer, DINO, real_neighbours())


def assess(answer):
    """llm_assessment() with the dinosaur's real neighbours."""
    return llm_assessment(answer, DINO, real_neighbours())


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
def test_router_sends_five_equal_neighbours_to_the_vote():
    assert route_after_neighbours({"neighbours": five(["Choking"])}) == "vote"


def test_router_same_set_in_another_order_is_still_unanimous():
    mixed = [neighbour(i, ["Fire", "Injuries"] if i % 2 else ["Injuries", "Fire"]) for i in range(1, 6)]
    assert route_after_neighbours({"neighbours": mixed}) == "vote"


def test_router_any_disagreement_goes_to_the_llm_even_four_against_one():
    four_one = five(["Choking"])[:4] + [neighbour(5, ["Cuts"])]
    assert route_after_neighbours({"neighbours": four_one}) == "llm"
    extra = five(["Fire"])[:4] + [neighbour(5, ["Fire", "Burns"])]
    assert route_after_neighbours({"neighbours": extra}) == "llm"


def test_router_empty_set_or_other_goes_to_the_llm():
    assert route_after_neighbours({"neighbours": five([])}) == "llm"
    assert route_after_neighbours({"neighbours": five(["Other"])}) == "llm"
    assert route_after_neighbours({"neighbours": five(["Choking", "Other"])}) == "llm"


def test_router_needs_five_neighbours_and_a_risk_text_to_quote():
    assert route_after_neighbours({"neighbours": five(["Choking"])[:4]}) == "llm"
    assert route_after_neighbours({"neighbours": five(["Choking"], risk="")}) == "llm"


# ---------------------------------------------------------------------------
# Vote route
# ---------------------------------------------------------------------------
def test_first_sentence():
    assert first_sentence("One  cause here. Another one.") == "One cause here."
    assert first_sentence("") == ""


def test_vote_answer_is_filled_by_the_code():
    neighbours = five(["Fire", "Injuries"], risk="Poor insulation can cause a fire. Second sentence.")
    neighbours[1]["law_names"] = ["Low Voltage Directive", "Toy Safety Directive"]
    result = vote_answer(neighbours)
    assert (result.status, result.decided_by, result.dropped, result.product_clues) == ("ok", "vote", [], [])
    assert [d.danger for d in result.dangers] == ["Fire", "Injuries"]
    first = result.dangers[0]
    assert first.match == "yes" and first.evidence_type == "pattern" and first.candidate_quote == "" and first.candidate_piece_ids == []
    assert first.neighbour_ids == [1, 2, 3, 4, 5]
    assert first.neighbour_sentence_id == "1-1"
    assert first.neighbour_quote == "Poor insulation can cause a fire."
    assert first.why == "All 5 similar past cases were flagged for this."
    assert first.laws[0] == "Toy Safety Directive"            # 5 votes, before the law with 1 vote
    assert "Low Voltage Directive" in first.laws


def test_vote_route_makes_no_llm_call_in_the_graph(monkeypatch):
    import boxes.analyst_v2 as module
    monkeypatch.setattr(module, "get_neighbours", lambda product, preset_ids=None: five(["Choking"]))
    llm = SeqLLM(good(LLMAnswer()))
    out = build_graph_v2(llm).invoke({"product": DINO, "alert_id": 1})
    assert llm.calls == []
    assert out["assessment"].decided_by == "vote" and out["repairs"] == ZERO


# ---------------------------------------------------------------------------
# Sentence ids (the LLM writes the id, the code fills the sentence)
# ---------------------------------------------------------------------------
def test_split_sentences_is_one_function_for_prompt_and_code():
    assert split_sentences("One.  Two!  Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("") == []


def test_user_prompt_numbers_every_sentence_like_774_2():
    text = build_user_prompt_b(DINO, real_neighbours())
    assert "PAST CASES (evidence, not the answer)" in text
    assert f"[{CUTS_ID}] {CUTS_SENTENCE}" in text
    assert f"[{CHOKING_ID}] {CHOKING_SENTENCE}" in text
    assert "[6435-2] Small children may put them in the mouth and choke." in text
    assert "STYRASSIC" not in text and "Risk types" in text


def test_resolve_sentence_finds_the_exact_sentence():
    owner, sentence, error = resolve_sentence(CHOKING_ID, real_neighbours())
    assert owner["alert_id"] == 11380 and sentence == CHOKING_SENTENCE and error is None
    assert resolve_sentence("[11380-1]", real_neighbours())[1] == CHOKING_SENTENCE     # brackets are tolerated


@pytest.mark.parametrize("bad, words", [
    ("hello", "not written like 774-2"),
    ("99999-1", "not one of the past cases"),
    ("11380-9", "has sentences 1 to"),
    ("11380-0", "has sentences 1 to"),
])
def test_resolve_sentence_errors(bad, words):
    assert words in resolve_sentence(bad, real_neighbours())[2]


def test_hard_check_passes_for_real_sentence_ids():
    answer = LLMAnswer(dangers=[danger()], dropped=[dropped()])
    assert hard_check(answer, DINO, real_neighbours()) == []


def test_hard_check_unknown_sentence_id_is_an_error_with_a_clear_message():
    problems = hard_check(LLMAnswer(dangers=[danger(neighbour_sentence_id="11380-9")]), DINO, real_neighbours())
    assert len(problems) == 1 and "11380-9" in problems[0] and "sentence id from the PAST CASES" in problems[0]


def test_hard_check_sentence_from_a_neighbour_without_the_risk_type_is_an_error():
    # 2728 is a Cuts case: its sentence cannot back a Choking claim, kept or dropped.
    wrong = danger(neighbour_ids=[2728, 11380], neighbour_sentence_id=CUTS_ID)
    problems = hard_check(LLMAnswer(dangers=[wrong]), DINO, real_neighbours())
    assert len(problems) == 1 and "does not have the risk type Choking" in problems[0]
    wrong_drop = dropped(danger="Fire")
    assert "does not have the risk type Fire" in hard_check(LLMAnswer(dropped=[wrong_drop]), DINO, real_neighbours())[0]


def test_hard_check_unknown_neighbour_ids_in_kept_and_dropped():
    answer = LLMAnswer(dangers=[danger(neighbour_ids=[11380, 99999])], dropped=[dropped(neighbour_ids=[88888])])
    problems = hard_check(answer, DINO, real_neighbours())
    assert len(problems) == 2 and "99999" in problems[0] and "88888" in problems[1]


def test_the_code_fills_neighbour_quote_with_the_exact_sentence():
    claims, _, _ = repair_(LLMAnswer(dangers=[danger()]))
    assert claims[0].neighbour_quote == CHOKING_SENTENCE and claims[0].neighbour_sentence_id == CHOKING_ID


def test_the_sentences_neighbour_is_added_to_neighbour_ids():
    claims, _, _ = repair_(LLMAnswer(dangers=[danger(neighbour_ids=[6435])]))   # cites 6435, sentence is from 11380
    assert claims[0].neighbour_ids == [6435, 11380]


def test_a_bad_sentence_id_triggers_one_retry_with_the_exact_message():
    llm = SeqLLM(good(LLMAnswer(dangers=[danger(neighbour_sentence_id="11380-9")])), good(LLMAnswer(dangers=[danger()])))
    out = run(llm)
    assert len(llm.calls) == 2 and out["assessment"] is not None and out["repairs"]["retries"] == 1
    assert "11380-9" in llm.calls[1][-1][1] and "has sentences 1 to" in llm.calls[1][-1][1]


def test_a_sentence_from_a_wrong_neighbour_triggers_the_retry():
    wrong = danger(neighbour_ids=[2728], neighbour_sentence_id=CUTS_ID)
    llm = SeqLLM(good(LLMAnswer(dangers=[wrong])), good(LLMAnswer(dangers=[danger()])))
    out = run(llm)
    assert len(llm.calls) == 2 and "does not have the risk type Choking" in llm.calls[1][-1][1]


def test_prompt_b_says_to_write_only_the_sentence_id():
    prompt = build_system_prompt_b()
    assert "ONLY the past cases that have this risk type" in prompt
    assert "ONE sentence from ONE past case" in prompt and "the closest" in prompt
    assert "Write ONLY that id in 'neighbour_sentence_id'" in prompt and "Do NOT copy the sentence" in prompt
    assert '"neighbour_quote"' not in prompt            # the LLM is not asked for a quote any more


# ---------------------------------------------------------------------------
# Prompt B
# ---------------------------------------------------------------------------
def test_prompt_b_holds_the_labels_the_steps_and_the_drop_rule():
    prompt = build_system_prompt_b()
    for name in load_dangers():
        assert f"* {name}:" in prompt
    assert "you MUST have written a pair" in prompt
    assert "NOT MENTIONED is NOT a reason to drop" in prompt
    assert "match 'partly'" in prompt
    assert "Do NOT write status, decided_by, neighbour_quote, candidate_quote, evidence_type or laws" in prompt
    assert "dev alert" not in prompt.lower()


def test_prompt_b_has_the_no_invention_rule_and_no_laws():
    prompt = build_system_prompt_b()
    assert ("In 'match_reason' and 'why', describe the product only with words from its description "
            "or from the neighbour_quote.") in prompt
    assert "Do not write laws" in prompt and '"laws"' not in prompt


def test_prompt_b_says_a_drop_needs_proof():
    prompt = build_system_prompt_b()
    assert "A drop needs PROOF" in prompt and "a product_clues pair for the dropped risk type" in prompt
    assert '{"piece": "D3", "risk_type": "Electric shock"}' in prompt        # the format example shows it


def test_prompt_b_says_read_the_product_first_and_only_point():
    prompt = build_system_prompt_b()
    assert "FIRST read the product" in prompt and "'product_clues'" in prompt and "[D1], [D2]" in prompt
    assert "you only point with ids" in prompt
    assert '{"piece": "D2", "risk_type": "Choking"}' in prompt and '"product_clues": [' in prompt
    assert "ONE risk type the piece is about" in prompt and "one per risk type" in prompt
    assert "candidate_piece_ids" not in prompt.replace("candidate_quote, evidence_type", "")   # the code fills it
    assert "'candidate_quote'" not in prompt                                  # the LLM is not asked for a quote


# ---------------------------------------------------------------------------
# Description pieces: the LLM reads the product first and points at [D1], [D2] ...
# ---------------------------------------------------------------------------
def test_split_pieces_cuts_at_commas_with_and_and_sentence_ends():
    assert split_pieces(DESCRIPTION) == ["Set consisting of a toy dinosaur", "glued-on eyes", "a charging cable.",
                                         "Size of toy dinosaur: 32 cm."]
    assert split_pieces("Red kettle, 1.5 l with lid and cord. Sold online.") == [
        "Red kettle", "1.5 l", "lid", "cord."]               # "Sold online." is noise and is removed
    assert split_pieces("") == []


# Real descriptions of the check alerts (the noise is the "Product sold online ..." sentence and ASINs).
RATTLE = ("Toy in a shape of a bear's head with a handle made of wood. Weight 23 g, size: 12 cm x 8 cm x 2.5 cm "
          "[L x W x H]. Product sold online, in particular via Amazon, ASIN: B08JLK2WM9.")


def test_the_product_sold_online_sentence_is_removed_before_numbering():
    assert split_pieces("Micro headless pin nailer in black and orange. Product sold online, in particular via Amazon.") == [
        "Micro headless pin nailer in black", "orange."]
    assert split_pieces("Star-shaped LED light string with battery case. Product sold online.") == [
        "Star-shaped LED light string", "battery case."]
    assert split_pieces("The product is sold on Amazon. Red kettle. Sold online.") == ["Red kettle."]


def test_the_asin_and_everything_in_that_sentence_never_gets_a_number():
    pieces = split_pieces(RATTLE)
    assert pieces == ["Toy in a shape of a bear's head", "a handle made of wood.", "Weight 23 g",
                      "size: 12 cm x 8 cm x 2.5 cm [L x W x H]."]
    assert not any("ASIN" in p or "Amazon" in p or "sold" in p for p in pieces)


def test_an_asin_inside_a_useful_sentence_removes_only_its_piece():
    assert split_pieces("Red kettle, ASIN B08JLK2WM9, 1.5 l capacity.") == ["Red kettle", "1.5 l capacity."]


def test_identification_numbers_and_unique_identifiers_are_removed():
    assert split_pieces("Wall socket, Product identification number: 12345, with a metal plate.") == [
        "Wall socket", "with a metal plate."]
    assert split_pieces("Garden lamp. Unique identifier: AB-99. Made of plastic.") == ["Garden lamp.", "Made of plastic."]


def test_numbering_starts_at_the_first_useful_piece():
    pieces = split_pieces("Product sold online. Red kettle with a glass jug.")
    assert pieces == ["Red kettle", "a glass jug."]                          # D1 is "Red kettle", not the noise


def test_text_with_only_noise_gives_no_pieces_and_a_clear_prompt_and_message():
    assert split_pieces("Product sold online, in particular via Amazon, ASIN: B08JLK2WM9.") == []
    nothing = ProductInput(category="Toys", product="Soft toy", description="Product sold online.")
    assert "(no usable description pieces: leave product_clues empty)" in build_user_prompt_b(nothing, real_neighbours())
    problems = hard_check(LLMAnswer(product_clues=[clue("D1", "Choking")]), nothing, real_neighbours())
    assert len(problems) == 1 and "The description has no pieces." in problems[0]


def test_words_that_look_a_bit_like_noise_but_are_not_stay():
    # "sold with a charger" is a real fact about the product; "particular" alone is no noise.
    assert split_pieces("Sold with a charger. Made of a particular plastic.") == ["Sold", "a charger.", "Made of a particular plastic."]


def test_the_prompt_never_shows_the_noise_but_the_original_description_is_unchanged():
    rattle = ProductInput(category="Toys", product="Rattle toy", description=RATTLE)
    text = build_user_prompt_b(rattle, real_neighbours())
    assert "[D2] a handle made of wood." in text and "ASIN" not in text and "Amazon" not in text
    assert "ASIN" in rattle.description                                      # we only hide it, we do not edit the input


def test_every_piece_is_an_exact_piece_of_the_description():
    for piece in split_pieces(DESCRIPTION):
        assert piece in DESCRIPTION


def test_user_prompt_shows_the_description_as_numbered_pieces():
    text = build_user_prompt_b(DINO, real_neighbours())
    assert "Description, one numbered piece per line:" in text
    assert "[D1] Set consisting of a toy dinosaur" in text and "[D2] glued-on eyes" in text
    assert "[D4] Size of toy dinosaur: 32 cm." in text
    assert text.index("[D1]") < text.index("PAST CASES")


def test_normalise_piece_ids_tolerates_brackets_and_small_d_and_finds_unknown_ones():
    pieces = split_pieces(DESCRIPTION)
    assert normalise_piece_ids(["D2", "[d3]", "D2"], pieces) == (["D2", "D3"], [])
    assert normalise_piece_ids(["D9", "D0", "x", "2"], pieces) == ([], ["D9", "D0", "x", "2"])
    assert pieces_text(["D2", "D3"], pieces) == "glued-on eyes ... a charging cable."


def test_hard_check_unknown_piece_id_in_a_clue_pair_is_an_error():
    answer = LLMAnswer(product_clues=[clue("D9", "Choking"), clue("D2", "Choking"), clue("[d8]", "Cuts")],
                       dangers=[danger()])
    problems = hard_check(answer, DINO, real_neighbours())
    assert len(problems) == 1
    assert "product_clues: unknown piece ids ['D9', '[d8]']" in problems[0] and "D1 to D4" in problems[0]


def test_hard_check_passes_for_real_clue_pairs_and_empty_clues():
    answer = LLMAnswer(product_clues=[clue("D2", "Choking"), clue("[d3]", "Cuts")], dangers=[danger(), cuts()])
    assert hard_check(answer, DINO, real_neighbours()) == []
    assert hard_check(LLMAnswer(), DINO, real_neighbours()) == []


def test_an_unknown_piece_id_triggers_one_retry_with_the_exact_message():
    llm = SeqLLM(good(LLMAnswer(product_clues=[clue("D9", "Choking")], dangers=[danger()])),
                 good(LLMAnswer(dangers=[danger()])))
    out = run(llm)
    assert len(llm.calls) == 2 and out["assessment"] is not None and out["repairs"]["retries"] == 1
    assert "unknown piece ids ['D9']" in llm.calls[1][-1][1] and "D1 to D4" in llm.calls[1][-1][1]


def test_resolve_clues_gives_pieces_per_risk_type_in_description_order():
    pieces = split_pieces(DESCRIPTION)
    clues = [clue("D3", "Choking"), clue("[d2]", "Choking"), clue("D2", "Choking"), clue("D3", "Cuts")]
    by_risk, used, ignored = resolve_clues(clues, pieces, real_neighbours())
    assert by_risk == {"Choking": ["D2", "D3"], "Cuts": ["D3"]} and ignored == 0
    assert used == [clue("D3", "Choking"), clue("D2", "Choking"), clue("D3", "Cuts")]       # clean, no repeats


def test_a_clue_whose_risk_type_is_not_in_the_checklist_is_ignored_and_counted():
    pieces = split_pieces(DESCRIPTION)
    # The checklist of the dinosaur's neighbours is Cuts and Choking: Fire is not on it.
    by_risk, used, ignored = resolve_clues([clue("D2", "Fire"), clue("D2", "Choking"), clue("D1", "Burns")],
                                           pieces, real_neighbours())
    assert by_risk == {"Choking": ["D2"]} and used == [clue("D2", "Choking")] and ignored == 2


def test_ignored_clues_are_counted_in_the_graph_and_are_not_an_error():
    llm = SeqLLM(good(LLMAnswer(product_clues=[clue("D2", "Fire"), clue("D2", "Choking")], dangers=[danger()])))
    out = run(llm)
    assert len(llm.calls) == 1 and out["repairs"]["clue_ignored"] == 1 and out["repairs"]["retries"] == 0
    assert out["assessment"].product_clues == EYES          # only the used pair stays in the final form


def test_the_code_fills_candidate_piece_ids_and_quote_from_the_clue_pairs():
    answer = LLMAnswer(product_clues=[clue("D3", "Choking"), clue("d2", "Choking"), clue("D1", "Cuts")],
                       dangers=[danger()])
    claims, _, _ = repair_(answer)
    assert claims[0].candidate_piece_ids == ["D2", "D3"]                   # description order
    assert claims[0].candidate_quote == "glued-on eyes ... a charging cable."
    assert claims[0].evidence_type == "product"


def test_a_piece_can_point_to_two_risk_types_one_pair_each():
    answer = LLMAnswer(product_clues=[clue("D2", "Choking"), clue("D2", "Cuts")], dangers=[danger(), cuts()])
    claims, _, _ = repair_(answer)
    assert [c.candidate_piece_ids for c in claims] == [["D2"], ["D2"]]


def test_clues_of_other_risk_types_do_not_leak_into_a_danger():
    claims, _, _ = repair_(LLMAnswer(product_clues=[clue("D3", "Cuts")], dangers=[danger()]))
    assert claims[0].candidate_piece_ids == [] and claims[0].evidence_type == "pattern"


def test_product_clues_in_the_final_form_are_clean_pairs():
    result, _ = assess(LLMAnswer(product_clues=[clue("[d2]", "Choking"), clue("D3", "Cuts"), clue("D2", "Choking")],
                                 dangers=[danger()]))
    assert result.product_clues == [clue("D2", "Choking"), clue("D3", "Cuts")]


def test_no_clues_give_an_empty_product_clues_and_pattern_evidence():
    result, _ = assess(LLMAnswer(product_clues=[], dangers=[danger()]))
    assert result.product_clues == [] and result.dangers[0].candidate_piece_ids == []


# ---------------------------------------------------------------------------
# Repairs: yes without proof, merges, status
# ---------------------------------------------------------------------------
def test_repair_no_clue_pair_means_pattern_evidence():
    claims, _, _ = repair_(LLMAnswer(dangers=[danger()]))
    assert claims[0].evidence_type == "pattern" and claims[0].candidate_quote == ""


def test_repair_a_clue_pair_means_product_evidence():
    claims, _, _ = repair_(LLMAnswer(product_clues=[clue("d2", "Choking")], dangers=[danger()]))
    assert claims[0].evidence_type == "product" and claims[0].candidate_quote == "glued-on eyes"
    assert claims[0].candidate_piece_ids == ["D2"]


def test_repair_merges_the_same_danger_into_one():
    first = danger(match="partly", neighbour_ids=[11380])
    second = danger(match="yes", neighbour_ids=[6435, 11380], neighbour_sentence_id="6435-1", why="Second text.")
    claims, _, counts = repair_(LLMAnswer(product_clues=EYES, dangers=[first, cuts(), second]))
    assert [c.danger for c in claims] == ["Choking", "Cuts"]            # one Choking, order of first appearance
    merged = claims[0]
    assert merged.neighbour_ids == [11380, 6435]                         # joined, no repeats
    assert merged.match == "yes" and merged.laws == ["Toy Safety Directive"]
    assert merged.why == "Eyes can come off."                            # the first entry's texts stay
    assert merged.neighbour_sentence_id == CHOKING_ID                    # and its sentence
    assert merged.candidate_piece_ids == ["D2"] and merged.candidate_quote == "glued-on eyes"
    assert merged.evidence_type == "product"
    assert counts["merges"] == 1


def test_no_kept_dangers_gives_not_enough_information():
    result, counts = assess(LLMAnswer(product_clues=CABLE, dangers=[], dropped=[dropped()]))   # a proven drop
    assert result.status == "not_enough_information" and result.decided_by == "llm" and result.dangers == []
    assert len(result.dropped) == 1 and counts["drop_undone"] == 0


def test_kept_dangers_give_status_ok_and_decided_by_llm():
    result, _ = assess(LLMAnswer(dangers=[danger()]))
    assert result.status == "ok" and result.decided_by == "llm"


def test_finish_sorts_yes_before_partly_and_keeps_the_rest_in_order():
    result, _ = assess(LLMAnswer(product_clues=EYES, dangers=[cuts(), danger(match="yes")]))
    assert [c.danger for c in result.dangers] == ["Choking", "Cuts"]
    result, _ = assess(LLMAnswer(dangers=[danger(match="partly"), cuts()]))
    assert [c.danger for c in result.dangers] == ["Choking", "Cuts"]


def test_yes_without_a_clue_pair_is_downgraded_to_partly_and_counted():
    claims, _, counts = repair_(LLMAnswer(dangers=[danger(match="yes")]))
    assert claims[0].match == "partly" and counts["yes_downgraded"] == 1


def test_yes_with_a_clue_pair_and_partly_stay_as_they_are():
    claims, _, counts = repair_(LLMAnswer(product_clues=EYES, dangers=[danger(match="yes"), cuts()]))
    assert [c.match for c in claims] == ["yes", "partly"] and counts["yes_downgraded"] == 0


def test_the_vote_route_keeps_its_yes():
    assert vote_answer(five(["Fire"])).dangers[0].match == "yes"


# ---------------------------------------------------------------------------
# Round 3, change 1: a drop needs proof from the description
# ---------------------------------------------------------------------------
def test_a_drop_with_real_proof_stays_dropped():
    result, counts = assess(LLMAnswer(product_clues=[clue("d3", "Cuts")], dangers=[danger()], dropped=[dropped()]))
    assert [d.danger for d in result.dropped] == ["Cuts"] and result.dropped[0].candidate_piece_ids == ["D3"]
    assert result.dropped[0].candidate_quote == "a charging cable."
    assert result.dropped[0].neighbour_quote == CUTS_SENTENCE
    assert [c.danger for c in result.dangers] == ["Choking"] and counts["drop_undone"] == 0


def test_a_drop_with_a_clue_for_another_risk_type_is_still_undone():
    result, counts = assess(LLMAnswer(product_clues=EYES, dangers=[], dropped=[dropped()]))   # clue is for Choking, not Cuts
    assert result.dropped == [] and counts["drop_undone"] == 1 and [c.danger for c in result.dangers] == ["Cuts"]


def test_a_drop_with_no_proof_is_moved_back_as_partly_and_counted():
    result, counts = assess(LLMAnswer(dangers=[danger()], dropped=[dropped()]))
    assert result.dropped == [] and counts["drop_undone"] == 1
    back = result.dangers[1]
    assert back.danger == "Cuts" and back.match == "partly" and back.evidence_type == "pattern"
    assert back.candidate_quote == "" and back.neighbour_quote == CUTS_SENTENCE and back.neighbour_ids == [2728]
    assert back.laws == ["Toy Safety Directive"]


def test_an_undone_drop_can_be_the_only_kept_danger():
    result, counts = assess(LLMAnswer(dangers=[], dropped=[dropped()]))
    assert result.status == "ok" and [c.danger for c in result.dangers] == ["Cuts"] and counts["drop_undone"] == 1


def test_an_undone_drop_of_an_already_kept_danger_is_not_duplicated():
    kept = cuts()
    result, counts = assess(LLMAnswer(dangers=[kept], dropped=[dropped()]))
    assert [c.danger for c in result.dangers] == ["Cuts"] and result.dropped == [] and counts["drop_undone"] == 1


def test_drop_undone_is_in_the_graph_counts_and_needs_no_retry():
    llm = SeqLLM(good(LLMAnswer(dangers=[danger()], dropped=[dropped()])))
    out = run(llm)
    assert len(llm.calls) == 1 and out["repairs"]["drop_undone"] == 1 and out["repairs"]["retries"] == 0
    assert [c.danger for c in out["assessment"].dangers] == ["Choking", "Cuts"]


# ---------------------------------------------------------------------------
# Laws (filled by the code)
# ---------------------------------------------------------------------------
def test_laws_from_counts_most_common_first_and_only_the_closed_list():
    n = [neighbour(1, ["Fire"], laws=("Low Voltage Directive",)),
         neighbour(2, ["Fire"], laws=("Toy Safety Directive", "Low Voltage Directive")),
         neighbour(3, ["Fire"], laws=("Not A Real Law", "Low Voltage Directive"))]
    assert laws_from(n) == ["Low Voltage Directive", "Toy Safety Directive"]
    assert laws_from([neighbour(1, ["Fire"], laws=())]) == []


def test_repair_fills_laws_from_the_cited_neighbours_that_have_the_danger():
    mine = [neighbour(1, ["Fire"], laws=("Low Voltage Directive",), risk="Overheats. Second."),
            neighbour(2, ["Fire"], laws=("Low Voltage Directive",)),
            neighbour(3, ["Cuts"], laws=("Toy Safety Directive",))]      # cited, but has no Fire
    answer = LLMAnswer(dangers=[danger(danger="Fire", neighbour_ids=[1, 3, 2], neighbour_sentence_id="1-1")])
    claims, _, _ = repair(answer, DINO, mine)
    assert claims[0].laws == ["Low Voltage Directive"]


def test_laws_in_the_final_form_come_from_the_neighbours_not_the_llm():
    result, _ = assess(LLMAnswer(dangers=[danger()]))
    assert result.dangers[0].laws == ["Toy Safety Directive"]


# ---------------------------------------------------------------------------
# Checklist and skipped
# ---------------------------------------------------------------------------
def test_checklist_lists_every_risk_type_closest_first_without_other_or_repeats():
    n = [neighbour(1, ["Fire", "Burns"]), neighbour(2, ["Other", "Fire"]), neighbour(3, ["Choking"]),
         neighbour(4, []), neighbour(5, ["Burns"])]
    assert checklist(n) == ["Fire", "Burns", "Choking"]


def test_user_prompt_b_ends_with_the_checklist_line():
    text = build_user_prompt_b(DINO, real_neighbours())
    assert text.rstrip().endswith("Check each of these: Cuts, Choking. Each must appear in dangers or dropped.")


def test_the_graph_sends_the_checklist_to_the_model():
    llm = SeqLLM(good(LLMAnswer(dangers=[danger()], dropped=[dropped()])))
    run(llm)
    assert "Check each of these: Cuts, Choking." in llm.calls[0][1][1]


def test_count_skipped_lists_neighbour_dangers_in_neither_list():
    assert count_skipped(LLMAnswer(dangers=[danger()]), real_neighbours()) == ["Cuts"]
    assert count_skipped(LLMAnswer(dangers=[danger()], dropped=[dropped()]), real_neighbours()) == []


def test_count_skipped_ignores_other():
    assert count_skipped(LLMAnswer(), five(["Other"])) == []


def test_skipped_is_in_the_repair_counts_without_a_retry(caplog):
    llm = SeqLLM(good(LLMAnswer(dangers=[danger()])))                        # Cuts is skipped
    with caplog.at_level(logging.INFO, logger="analyst_v2"):
        out = run(llm)
    assert len(llm.calls) == 1 and out["repairs"]["skipped"] == 1 and out["repairs"]["retries"] == 0
    assert "skipped_dangers=['Cuts']" in caplog.text and "'skipped': 1" in caplog.text


# ---------------------------------------------------------------------------
# The graph: LLM route and the one retry
# ---------------------------------------------------------------------------
def test_llm_route_good_first_answer_makes_one_call_and_no_retry():
    llm = SeqLLM(good(LLMAnswer(product_clues=EYES + CABLE, dangers=[danger()], dropped=[dropped()])))
    out = run(llm)
    assert len(llm.calls) == 1
    assert out["error"] is None and out["assessment"].decided_by == "llm"
    assert out["repairs"] == ZERO
    assert llm.calls[0][0][0] == "system" and "glued-on eyes" in llm.calls[0][1][1]


def test_a_parsing_error_gets_one_retry_with_its_message():
    llm = SeqLLM(broken("Field required: why"), good(LLMAnswer(dangers=[danger()])))
    out = run(llm)
    assert len(llm.calls) == 2 and "Field required: why" in llm.calls[1][-1][1]
    assert out["assessment"] is not None and out["repairs"]["retries"] == 1


def test_always_broken_is_tried_exactly_twice_then_recorded_as_failed():
    llm = SeqLLM(broken("still not valid"))
    out = run(llm)
    assert len(llm.calls) == 2                           # one try + ONE retry, never a third
    assert out["assessment"] is None and "still not valid" in out["error"]
    assert out["repairs"]["retries"] == 1


def test_a_bad_sentence_id_twice_is_recorded_as_failed_after_two_calls():
    llm = SeqLLM(good(LLMAnswer(dangers=[danger(neighbour_sentence_id="11380-9")])))
    out = run(llm)
    assert len(llm.calls) == 2 and out["assessment"] is None and "11380-9" in out["error"]


def test_clue_pairs_in_the_graph_fill_the_quote_and_need_no_retry():
    llm = SeqLLM(good(LLMAnswer(product_clues=EYES, dangers=[danger()])))
    out = run(llm)
    assert len(llm.calls) == 1 and out["repairs"]["retries"] == 0
    assert out["assessment"].dangers[0].candidate_quote == "glued-on eyes"
    assert out["assessment"].product_clues == EYES and out["assessment"].dangers[0].evidence_type == "product"


def test_duplicate_danger_from_the_llm_is_merged_in_the_graph():
    second = danger(neighbour_ids=[6435], neighbour_sentence_id="6435-1")
    llm = SeqLLM(good(LLMAnswer(dangers=[danger(), second])))
    out = run(llm)
    assert len(out["assessment"].dangers) == 1 and out["repairs"]["merges"] == 1
