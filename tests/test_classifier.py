"""Tests for the classifier blocks (S4): make_answers, train_classifier, classifier_guess.
Run them with:
    python -m pytest tests/test_classifier.py -v
"""
import numpy as np
import pytest

from boxes.classifier import classifier_guess, make_answers, train_classifier


def test_classifier_builds_the_answers_table():
    # Your test. It checks both labels, a value that is [] and a value that is None.
    alerts = [
        {"index": 1, "risk_types": ["Fire", "Explosion"], "law_names": ["Law A"]},
        {"index": 2, "risk_types": ["Chemical"], "law_names": ["Law B", "Law C"]},
        {"index": 3, "risk_types": [], "law_names": None},
    ]
    card_numbers = [1, 2, 3]

    Y_risk, classes_risk = make_answers(alerts, "risk_types", card_numbers)
    assert classes_risk == ["Chemical", "Explosion", "Fire"]
    assert (Y_risk == [[0, 1, 1], [1, 0, 0], [0, 0, 0]]).all()

    Y_law, classes_law = make_answers(alerts, "law_names", card_numbers)
    assert classes_law == ["Law A", "Law B", "Law C"]
    assert (Y_law == [[1, 0, 0], [0, 1, 1], [0, 0, 0]]).all()


# The 3 real library cards from the spec (cards 2, 4 and 13), as tiny dictionaries.
THREE_CARDS = [
    {"index": 2, "risk_types": ["Chemical", "Choking"]},
    {"index": 4, "risk_types": ["Injuries"]},
    {"index": 13, "risk_types": ["Microbiological"]},
]


def test_make_answers_three_cards():
    # Spec example: the classes are A to Z and Y has one row per card.
    Y, classes = make_answers(THREE_CARDS, "risk_types", [2, 4, 13])
    assert classes == ["Chemical", "Choking", "Injuries", "Microbiological"]
    # .tolist() turns the table into a plain list, so "==" can compare it.
    assert Y.tolist() == [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def test_make_answers_follows_the_card_order():
    # The same cards in another order: the ROWS swap, the columns (classes) stay the same.
    Y, classes = make_answers(THREE_CARDS, "risk_types", [13, 2, 4])
    assert classes == ["Chemical", "Choking", "Injuries", "Microbiological"]
    assert Y.tolist() == [[0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 0]]


def test_make_answers_empty_values_give_zero_row():
    # Rule 2: an alert with no values keeps its row, all 0s (None and [] both count).
    alerts = [{"index": 1, "risk_types": ["Fire"]}, {"index": 2, "risk_types": None}, {"index": 3, "risk_types": []}]
    Y, classes = make_answers(alerts, "risk_types", [1, 2, 3])
    assert classes == ["Fire"]
    assert Y.tolist() == [[1], [0], [0]]


def test_make_answers_repeated_value_counts_once():
    # Rule 4: the same value twice in one alert is still a single 1.
    Y, classes = make_answers([{"index": 1, "risk_types": ["Fire", "Fire"]}], "risk_types", [1])
    assert classes == ["Fire"]
    assert Y.tolist() == [[1]]


def test_make_answers_unknown_card_stops():
    # Rule 1: card 99 is not in the alerts, so we stop. "with pytest.raises(X)" means the
    # code inside MUST stop with error type X; if it does not, the test fails.
    with pytest.raises(ValueError):
        make_answers(THREE_CARDS, "risk_types", [2, 99])


def test_make_answers_repeated_card_stops():
    # Rule 3: the same card number twice.
    with pytest.raises(ValueError):
        make_answers(THREE_CARDS, "risk_types", [2, 2])


def test_make_answers_empty_card_numbers_stops():
    # Rule 5: no cards at all.
    with pytest.raises(ValueError):
        make_answers(THREE_CARDS, "risk_types", [])


def test_make_answers_wrong_label_stops():
    # Rule 6: "risk_type" (no "s") is not a field of the alerts. Without this error every
    # row would become all 0s and the model would learn nothing.
    with pytest.raises(ValueError):
        make_answers(THREE_CARDS, "risk_type", [2, 4, 13])


def test_make_answers_no_value_anywhere_stops():
    # The extra rule: if no alert has any value, Y would have 0 columns, so we stop.
    alerts = [{"index": 1, "risk_types": []}, {"index": 2, "risk_types": None}]
    with pytest.raises(ValueError):
        make_answers(alerts, "risk_types", [1, 2])


# ---------------------------------------------------------------------------
# Block 2: train_classifier. A tiny made-up table where we know the right answer:
# type 0 ("big") is true for big numbers, type 1 ("small") is true for small numbers.
# ---------------------------------------------------------------------------
TOY_X = np.array([[0.0], [1.0], [2.0], [3.0], [0.5], [2.5]])
TOY_Y = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [0, 1], [1, 0]])


def test_train_classifier_learns_the_tiny_table():
    model = train_classifier(TOY_X, TOY_Y)
    chances = model.predict_proba(np.array([[3.0], [0.0]]))
    assert chances.shape == (2, 2)             # 2 alerts, 2 types
    assert chances[0, 0] > 0.5 > chances[0, 1]  # a big number: "big" is likely, "small" is not
    assert chances[1, 1] > 0.5 > chances[1, 0]  # a small number: the other way round


def test_train_classifier_gives_the_same_model_every_time():
    # The fixed seed: the same data must give the same chances twice.
    first = train_classifier(TOY_X, TOY_Y).predict_proba(np.array([[1.7]]))
    second = train_classifier(TOY_X, TOY_Y).predict_proba(np.array([[1.7]]))
    assert np.allclose(first, second)


def test_train_classifier_balanced_still_trains():
    model = train_classifier(TOY_X, TOY_Y, balanced=True)
    assert model.predict_proba(np.array([[3.0]])).shape == (1, 2)


def test_train_classifier_rows_differ_stops():
    with pytest.raises(ValueError):                    # rule 1
        train_classifier(TOY_X, TOY_Y[:5])


def test_train_classifier_no_rows_stops():
    with pytest.raises(ValueError):                    # rule 2
        train_classifier(TOY_X[:0], TOY_Y[:0])


def test_train_classifier_one_value_column_stops():
    with pytest.raises(ValueError):                    # rule 3: a column of all 0s
        train_classifier(TOY_X, np.zeros((6, 2), dtype=int))


def test_train_classifier_missing_numbers_stops():
    bad_x = TOY_X.copy()
    bad_x[2, 0] = np.nan
    with pytest.raises(ValueError):                    # rule 5
        train_classifier(bad_x, TOY_Y)


def test_train_classifier_answers_other_than_0_and_1_stop():
    bad_y = TOY_Y.copy()
    bad_y[0, 0] = 2
    with pytest.raises(ValueError):                    # rule 6
        train_classifier(TOY_X, bad_y)


# ---------------------------------------------------------------------------
# Block 3: classifier_guess. A fake model that returns fixed chances, so we can
# check the picking without training anything.
# ---------------------------------------------------------------------------
class FakeModel:
    """Looks like a trained model: predict_proba returns the chances we hand it."""

    def __init__(self, chances):
        self.chances = np.array(chances)

    def predict_proba(self, X):
        return self.chances


CLASSES = ["Chemical", "Choking", "Fire", "Injuries"]


def test_classifier_guess_takes_the_highest_chance():
    model = FakeModel([[0.07, 0.12, 0.31, 0.61], [0.88, 0.10, 0.02, 0.05]])
    assert classifier_guess(model, None, CLASSES) == [["Injuries"], ["Chemical"]]


def test_classifier_guess_tie_goes_to_the_first_name():
    # Choking and Fire both have 0.20: the first in A to Z order wins.
    model = FakeModel([[0.10, 0.20, 0.20, 0.10]])
    assert classifier_guess(model, None, CLASSES) == [["Choking"]]


def test_classifier_guess_keeps_the_alert_order_and_gives_one_guess_each():
    model = FakeModel([[0.9, 0.0, 0.0, 0.1], [0.0, 0.0, 0.0, 1.0], [0.0, 0.8, 0.1, 0.1]])
    guesses = classifier_guess(model, None, CLASSES)
    assert guesses == [["Chemical"], ["Injuries"], ["Choking"]]
    assert all(len(g) == 1 for g in guesses)   # always exactly one guess per alert


def test_classifier_guess_with_a_real_trained_model():
    model = train_classifier(TOY_X, TOY_Y)
    assert classifier_guess(model, np.array([[3.0], [0.0]]), ["Big", "Small"]) == [["Big"], ["Small"]]
