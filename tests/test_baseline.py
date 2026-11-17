"""Tests for the three baseline methods on a tiny made-up library (no embeddings needed)."""
import numpy as np

from boxes.baseline import category_rule_guesses, luck_guesses, vote_guesses

# A tiny library of 5 cards. "index" is the card number.
LIBRARY = [
    {"index": 10, "category": "Toys",      "risk_types": ["Choking"],           "law_names": ["Toy Safety Directive"]},
    {"index": 11, "category": "Toys",      "risk_types": ["Choking", "Cuts"],   "law_names": ["Toy Safety Directive"]},
    {"index": 12, "category": "Toys",      "risk_types": ["Chemical"],          "law_names": ["REACH Regulation"]},
    {"index": 13, "category": "Cosmetics", "risk_types": ["Chemical"],          "law_names": ["Cosmetic Products Regulation"]},
    {"index": 14, "category": "Cosmetics", "risk_types": [],                    "law_names": None},
]


def test_luck_says_the_most_common_value_for_every_alert():
    # Danger counts: Chemical 2, Choking 2 ... a tie is broken by first seen (Choking comes first).
    guesses = luck_guesses(LIBRARY, 3, "risk_types")
    assert guesses == [["Choking"], ["Choking"], ["Choking"]]


def test_category_rule_uses_the_category_and_leaves_unknown_ones_empty():
    alerts = [{"category": "Toys"}, {"category": "Cosmetics"}, {"category": "Boats"}]
    assert category_rule_guesses(LIBRARY, alerts, "risk_types") == [["Choking"], ["Chemical"], []]
    # Cosmetics has one law and one missing law: the missing one is just skipped.
    assert category_rule_guesses(LIBRARY, alerts, "law_names") == [["Toy Safety Directive"], ["Cosmetic Products Regulation"], []]


def test_vote_takes_the_value_with_most_votes():
    # Neighbours 10, 11, 12: Choking has 2 votes, Cuts 1, Chemical 1.
    assert vote_guesses(np.array([[10, 11, 12]]), LIBRARY, "risk_types") == [["Choking"]]


def test_vote_tie_goes_to_the_closest_neighbour():
    # Neighbours 12 then 10: Chemical 1 vote, Choking 1 vote. 12 is closest, so Chemical wins.
    assert vote_guesses(np.array([[12, 10]]), LIBRARY, "risk_types") == [["Chemical"]]
    # Reverse the order: now 10 is closest, so Choking wins.
    assert vote_guesses(np.array([[10, 12]]), LIBRARY, "risk_types") == [["Choking"]]


def test_vote_gives_an_empty_guess_when_no_neighbour_has_a_value():
    # Card 14 has no dangers and no laws.
    assert vote_guesses(np.array([[14]]), LIBRARY, "risk_types") == [[]]
    assert vote_guesses(np.array([[14]]), LIBRARY, "law_names") == [[]]


# ---------------------------------------------------------------------------
# S4 Block 4: the comparison with a margin of error.
# ---------------------------------------------------------------------------
import pytest

from boxes.baseline import _macro_f1_of_rows, _tables_for, compare_methods
from boxes.scorecard import macro_f1


def _tiny_dev():
    """40 made-up dev alerts: 10 of each mix of (copy or not) x (Chemical or not), so every view has rows."""
    dev = []
    for copy in (False, True):
        for chemical in (False, True):
            for i in range(10):
                danger = "Chemical" if chemical else ("Fire" if i % 2 else "Choking")
                dev.append({"risk_types": [danger], "law_names": ["Law A" if i % 2 else "Law B"],
                            "same_words_in_library": copy})
    return dev


def test_fast_macro_f1_gives_the_same_number_as_the_scorecard():
    guesses = [["Fire"], ["Fire"], ["Choking"], ["Chemical"]]
    dev = [{"risk_types": t} for t in ([["Fire", "Injuries"], ["Choking"], ["Choking"], ["Chemical"]])]
    T, P, _ = _tables_for(dev, guesses, "risk_types")
    fast = _macro_f1_of_rows(T, P, np.arange(4))
    assert fast == pytest.approx(macro_f1(guesses, [a["risk_types"] for a in dev]))
    # A part of the rows: only types that are true in those rows are averaged, as in macro_f1.
    rows = np.array([0, 1])
    assert _macro_f1_of_rows(T, P, rows) == pytest.approx(
        macro_f1([guesses[0], guesses[1]], [dev[0]["risk_types"], dev[1]["risk_types"]]))


def test_compare_methods_says_better_when_the_challenger_is_right_and_the_base_is_wrong():
    dev = _tiny_dev()
    truth = {label: [list(a[label]) for a in dev] for label in ("risk_types", "law_names")}
    wrong = {label: [["Nothing"] for _ in dev] for label in truth}   # a guess that is never true
    table = compare_methods(dev, wrong, truth, n_boot=200)
    assert len(table) == 16                                   # 2 labels x 4 views x 2 measures
    assert (table["verdict"] == "better").all()
    assert (table["classifier"] == 1.0).all() and (table["vote"] == 0.0).all()


def test_compare_methods_says_tie_for_two_identical_methods():
    dev = _tiny_dev()
    same = {label: [list(a[label]) for a in dev] for label in ("risk_types", "law_names")}
    table = compare_methods(dev, same, same, n_boot=200)
    assert (table["difference"] == 0).all()
    assert (table["verdict"] == "tie").all()
