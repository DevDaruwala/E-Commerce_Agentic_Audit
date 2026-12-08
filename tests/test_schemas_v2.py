"""Tests for the v2 forms: LLMAnswer (what the LLM fills in) and RiskAssessmentV2 (the final answer)."""
import pytest
from pydantic import ValidationError

from boxes.schemas_v2 import Clue, DangerClaimV2, DroppedV2, LLMAnswer, LLMDanger, LLMDropped, RiskAssessmentV2


def llm_danger(**changes):
    """The fields of one good LLMDanger (the dinosaur's Choking), with changes for each test."""
    fields = dict(danger="Choking", neighbour_ids=[11380], neighbour_sentence_id="11380-1",
                  match="yes", match_reason="Same detachable eyes.",
                  why="Eyes can come off.", what_to_check="pull test")
    fields.update(changes)
    return fields


def llm_dropped(**changes):
    fields = dict(danger="Cuts", neighbour_ids=[2728], neighbour_sentence_id="2728-1",
                  drop_reason="The description rules it out.")
    fields.update(changes)
    return fields


def claim(**changes):
    """One good final claim: the LLM's fields plus what the code fills (quote, laws, evidence_type)."""
    fields = llm_danger(neighbour_quote="Small parts can easily detach (plastic eye).",
                        candidate_piece_ids=["D2"], candidate_quote="glued-on eyes", evidence_type="product")
    fields.update(changes)
    return DangerClaimV2(**fields)


def test_field_order_is_the_thinking_order():
    # The model writes the fields in this order: neighbour first, verdict, then explanation.
    assert list(LLMDanger.model_fields) == [
        "danger", "neighbour_ids", "neighbour_sentence_id", "match",
        "match_reason", "why", "what_to_check"]
    assert list(LLMDropped.model_fields) == [
        "danger", "neighbour_ids", "neighbour_sentence_id", "drop_reason"]
    # The LLM reads the product FIRST: product_clues is the top field.
    assert list(LLMAnswer.model_fields) == ["product_clues", "dangers", "dropped"]


def test_good_llm_answer_passes_and_product_clues_are_pairs():
    answer = LLMAnswer(product_clues=[{"piece": "D2", "risk_type": "Choking"}, Clue(piece="D3", risk_type="Fire")],
                       dangers=[LLMDanger(**llm_danger())], dropped=[])
    assert answer.product_clues[0] == Clue(piece="D2", risk_type="Choking") and answer.product_clues[1].risk_type == "Fire"
    assert LLMAnswer().product_clues == []                 # product_clues may be empty


def test_a_clue_needs_a_piece_and_one_codebook_risk_type():
    assert list(Clue.model_fields) == ["piece", "risk_type"]
    for bad in ({"piece": "D2", "risk_type": "Toxic"}, {"piece": "D2", "risk_type": "Other"},
                {"piece": "  ", "risk_type": "Fire"}, {"piece": "D2"}, {"risk_type": "Fire"},
                {"piece": "D2", "risk_type": ["Fire", "Burns"]}, {"piece": "D2", "risk_type": "Fire", "extra": 1}):
        with pytest.raises(ValidationError):
            Clue(**bad)
    with pytest.raises(ValidationError):                   # a bare piece id is no longer a clue
        LLMAnswer(product_clues=["D2"])


def test_the_llm_cannot_write_the_code_fields():
    # The code fills these, so the LLM form has no such fields (also: the LLM never copies the sentence).
    for extra in ("status", "decided_by", "evidence_type", "laws", "neighbour_quote", "candidate_quote",
                  "candidate_piece_ids"):
        with pytest.raises(ValidationError):
            LLMAnswer(dangers=[], dropped=[], **{extra: "x"})
        with pytest.raises(ValidationError):
            LLMDanger(**llm_danger(), **{extra: "x"})
        with pytest.raises(ValidationError):
            LLMDropped(**llm_dropped(), **{extra: "x"})


def test_unknown_danger_fails():
    for bad in ("Toxic", "Other"):
        with pytest.raises(ValidationError):
            LLMDanger(**llm_danger(danger=bad))


def test_match_must_be_yes_or_partly():
    with pytest.raises(ValidationError):
        LLMDanger(**llm_danger(match="no"))
    LLMDanger(**llm_danger(match="partly"))


def test_neighbour_ids_and_sentence_id_are_required():
    with pytest.raises(ValidationError):
        LLMDanger(**llm_danger(neighbour_ids=[]))
    with pytest.raises(ValidationError, match="neighbour_sentence_id must not be empty"):
        LLMDanger(**llm_danger(neighbour_sentence_id="  "))
    with pytest.raises(ValidationError):
        LLMDropped(**llm_dropped(neighbour_ids=[]))


@pytest.mark.parametrize("field", ["match_reason", "why", "what_to_check"])
def test_empty_text_fields_fail(field):
    with pytest.raises(ValidationError, match=f"{field} must not be empty"):
        LLMDanger(**llm_danger(**{field: ""}))


def test_dropped_needs_a_reason_and_has_no_proof_field_of_its_own():
    with pytest.raises(ValidationError, match="drop_reason must not be empty"):
        LLMDropped(**llm_dropped(drop_reason=" "))
    # The proof is a clue pair in product_clues, so the LLM item has no proof field.
    assert "candidate_piece_ids" not in LLMDropped.model_fields


def test_final_claim_needs_the_code_filled_quote():
    with pytest.raises(ValidationError, match="neighbour_quote must not be empty"):
        claim(neighbour_quote=" ")


def test_final_claim_laws_must_come_from_the_closed_list():
    assert claim(laws=["Toy Safety Directive"]).laws == ["Toy Safety Directive"]
    assert claim().laws == []
    with pytest.raises(ValidationError):
        claim(laws=["Made Up Law"])


def test_evidence_type_must_agree_with_candidate_quote():
    claim(candidate_piece_ids=[], candidate_quote="", evidence_type="pattern")
    with pytest.raises(ValidationError, match="must be 'product'"):
        claim(candidate_quote="glued-on eyes", evidence_type="pattern")
    with pytest.raises(ValidationError, match="must be 'pattern'"):
        claim(candidate_piece_ids=[], candidate_quote="", evidence_type="product")


def test_piece_ids_and_quote_must_be_filled_together():
    with pytest.raises(ValidationError, match="filled together"):
        claim(candidate_piece_ids=["D2"], candidate_quote="", evidence_type="pattern")
    with pytest.raises(ValidationError, match="filled together"):
        claim(candidate_piece_ids=[], candidate_quote="glued-on eyes", evidence_type="product")


def test_final_dropped_needs_real_proof_text():
    fields = llm_dropped(neighbour_quote="The dinosaur's tail has rough edges.", candidate_piece_ids=["D3"],
                         candidate_quote="a charging cable.")
    DroppedV2(**fields)
    with pytest.raises(ValidationError, match="candidate_quote must not be empty"):
        DroppedV2(**{**fields, "candidate_quote": ""})
    with pytest.raises(ValidationError):
        DroppedV2(**{**fields, "candidate_piece_ids": []})


def test_final_form_ok_needs_a_danger():
    RiskAssessmentV2(status="ok", decided_by="llm", dangers=[claim()])
    with pytest.raises(ValidationError, match="needs at least one danger"):
        RiskAssessmentV2(status="ok", decided_by="llm", dangers=[])


def test_final_form_not_enough_information_has_no_dangers():
    RiskAssessmentV2(status="not_enough_information", decided_by="llm", dangers=[])
    with pytest.raises(ValidationError, match="must have no dangers"):
        RiskAssessmentV2(status="not_enough_information", decided_by="llm", dangers=[claim()])


def test_final_form_rejects_the_same_danger_twice_and_extra_fields():
    with pytest.raises(ValidationError, match="claimed twice"):
        RiskAssessmentV2(status="ok", decided_by="llm", dangers=[claim(), claim()])
    with pytest.raises(ValidationError):
        RiskAssessmentV2(status="ok", decided_by="llm", dangers=[claim()], note="x")


def test_decided_by_is_vote_or_llm():
    with pytest.raises(ValidationError):
        RiskAssessmentV2(status="ok", decided_by="human", dangers=[claim()])
