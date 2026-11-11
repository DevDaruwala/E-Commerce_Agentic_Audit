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
