"""Tests for the S7 dev tools: weighted guess, gated guess, resume. No model, no GPU, no dev data needed."""
import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = load("run_s7_dev")
score = load("score_s7_dev")


def test_weighted_guess_with_equal_weights_is_the_vote():
    from boxes.baseline import vote_guesses
    rng = random.Random(0)
    kinds = ["Chemical", "Fire", "Burns", "Choking", "Injuries"]
    library = [{"index": i, "risk_types": rng.sample(kinds, rng.randint(1, 3)), "law_names": []} for i in range(200)]
    by_id = {a["index"]: a for a in library}
    for _ in range(100):
        ids = rng.sample(range(200), 5)
        assert run.weighted_guess([by_id[i]["risk_types"] for i in ids], [1] * 5) == vote_guesses([ids], library, "risk_types")[0]


def test_rank_weights_let_the_closest_win_when_it_is_alone_against_a_split():
    # closest has A; the others split between B and C. Rank: A=1, B=1/2+1/4=0.75, C=1/3+1/5=0.53 -> A. Plain vote: tie of 1 each -> closest's A.
    assert run.weighted_guess([["A"], ["B"], ["C"], ["B"], ["C"]], run.RANK_WEIGHTS) == ["A"]
    # four neighbours say B, the closest says A: plain vote B (4 to 1), rank 1 against 1.28 -> B
    assert run.weighted_guess([["A"], ["B"], ["B"], ["B"], ["B"]], run.RANK_WEIGHTS) == ["B"]
    # B is only 3rd to 5th: plain vote B (3 to 1), rank B = 1/3+1/4+1/5 = 0.78 against A = 1 -> A
    assert run.weighted_guess([["A"], ["C"], ["B"], ["B"], ["B"]], [1] * 5) == ["B"]
    assert run.weighted_guess([["A"], ["C"], ["B"], ["B"], ["B"]], run.RANK_WEIGHTS) == ["A"]


def test_weighted_guess_with_no_types_is_empty():
    assert run.weighted_guess([[], [], [], [], []], run.RANK_WEIGHTS) == []


def llm_record(first_match, first_evidence, first="Fire", ok=True):
    dangers = [{"danger": first, "match": first_match, "evidence_type": first_evidence}] if ok else []
    return {"ok": ok, "assessment": {"dangers": dangers}}


def test_gated_guess_changes_only_for_yes_with_product_pieces():
    assert score.gated_guess(llm_record("yes", "product"), ["Chemical"]) == ["Fire"]
    assert score.gated_guess(llm_record("yes", "pattern"), ["Chemical"]) == ["Chemical"]
    assert score.gated_guess(llm_record("partly", "product"), ["Chemical"]) == ["Chemical"]
    assert score.gated_guess({"ok": False, "assessment": None}, ["Chemical"]) == ["Chemical"]
    assert score.gated_guess(llm_record("yes", "product", ok=False), ["Chemical"]) == ["Chemical"]


def test_llm_guess_one_multi_and_failed():
    rec = {"ok": True, "assessment": {"dangers": [{"danger": "A"}, {"danger": "B"}, {"danger": "A"}]}}
    assert score.llm_guess(rec, False) == ["A"]
    assert score.llm_guess(rec, True) == ["A", "B"]
    assert score.llm_guess({"ok": False, "assessment": None}, True) == []


def test_verdict():
    assert score.verdict(0.01, 0.05) == "PASS"
    assert score.verdict(-0.05, -0.01) == "FAIL"
    assert score.verdict(-0.01, 0.05) == "TIE"


def test_done_ids_reads_a_resume_file(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps({"alert_id": 3}) + "\n" + json.dumps({"alert_id": 7}) + "\n")
    assert run.done_ids(path) == {3, 7}
    assert run.done_ids(tmp_path / "missing.jsonl") == set()
