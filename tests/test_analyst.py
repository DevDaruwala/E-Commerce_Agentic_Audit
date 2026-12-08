import pytest

from boxes.analyst import (build_graph, build_system_prompt, build_user_prompt, check_assessment,
                           get_neighbours)
from boxes.schemas import DangerClaim, ProductInput, RiskAssessment, load_dangers

DESCRIPTION = "Set consisting of a toy dinosaur with glued-on eyes and a charging cable. Size of toy dinosaur: 32 cm."
DINO = ProductInput(category="Toys", product="Soft toy", description=DESCRIPTION)
IDS = [2728, 6435, 11380, 1665, 123]   # library alerts (the dinosaur's real neighbours)


def claim(**changes):
    fields = dict(danger="Choking", evidence_type="product", quote="glued-on eyes",
                  why="Eyes can come off.", what_to_check="pull test")
    fields.update(changes)
    return DangerClaim(**fields)


def test_neighbours_have_the_agreed_fields_and_no_brand():
    found = get_neighbours(DINO, preset_ids=IDS)
    assert [n["alert_id"] for n in found] == IDS
    assert set(found[0]) == {"alert_id", "category", "product", "name", "description",
                             "risk_types", "risk_description", "law_names"}


def test_neighbours_come_from_the_library_only():
    from boxes.probes import load_dev
    dev_ids = {a["index"] for a in load_dev()}
    assert not dev_ids & {n["alert_id"] for n in get_neighbours(DINO, preset_ids=IDS)}


def test_system_prompt_holds_all_labels_and_the_rules():
    prompt = build_system_prompt()
    for name in load_dangers():
        assert f"* {name}:" in prompt
    assert "NO INVENTION" in prompt
    assert "FORMAT EXAMPLE" in prompt
    assert "dev alert" not in prompt.lower()


def test_user_prompt_has_candidate_and_past_cases_without_brand_or_answer():
    text = build_user_prompt(DINO, get_neighbours(DINO, preset_ids=IDS))
    assert "PAST CASES (evidence, not the answer)" in text
    assert "[alert_id 6435]" in text
    assert "STYRASSIC" not in text          # the candidate's brand never enters
    assert "Risk types" in text             # the neighbours' answers do (they are evidence)


def test_check_passes_for_a_real_quote_and_known_ids():
    a = RiskAssessment(status="ok", dangers=[claim(), claim(danger="Cuts", evidence_type="pattern", quote=None, neighbour_ids=[2728])])
    assert check_assessment(a, DINO, set(IDS)) == []


def test_check_finds_a_quote_that_is_not_in_the_description():
    a = RiskAssessment(status="ok", dangers=[claim(quote="sharp edges")])
    assert "quote not in the description" in check_assessment(a, DINO, set(IDS))[0]


def test_check_finds_an_unknown_neighbour_id():
    a = RiskAssessment(status="ok", dangers=[claim(evidence_type="pattern", quote=None, neighbour_ids=[6435, 99999])])
    assert "99999" in check_assessment(a, DINO, set(IDS))[0]


def test_check_ignores_extra_spaces_in_the_quote():
    a = RiskAssessment(status="ok", dangers=[claim(quote="glued-on   eyes")])
    assert check_assessment(a, DINO, set(IDS)) == []


class FakeLLM:
    """Stands in for the model: returns what with_structured_output(include_raw=True) returns."""
    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def invoke(self, messages):
        self.seen = messages
        return self.reply


def test_graph_runs_end_to_end_with_a_fake_model():
    assessment = RiskAssessment(status="ok", dangers=[claim()])
    llm = FakeLLM({"raw": None, "parsed": assessment, "parsing_error": None})
    out = build_graph(llm).invoke({"product": DINO, "preset_ids": IDS})
    assert out["assessment"] == assessment and out["error"] is None and out["problems"] == []
    assert [n["alert_id"] for n in out["neighbours"]] == IDS
    assert llm.seen[0][0] == "system" and "glued-on eyes" in llm.seen[1][1]


def test_graph_keeps_the_failure_and_the_check_problems():
    bad = FakeLLM({"raw": None, "parsed": None, "parsing_error": ValueError("not valid")})
    out = build_graph(bad).invoke({"product": DINO, "preset_ids": IDS})
    assert out["assessment"] is None and "not valid" in out["error"] and out["problems"] == []
    wrong = RiskAssessment(status="ok", dangers=[claim(quote="made up words")])
    out = build_graph(FakeLLM({"raw": None, "parsed": wrong, "parsing_error": None})).invoke({"product": DINO, "preset_ids": IDS})
    assert len(out["problems"]) == 1
