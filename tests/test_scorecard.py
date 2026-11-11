from boxes.scorecard import is_right
from boxes.scorecard import macro_f1    


def test_one_guess_equals_the_one_true_value():
    assert is_right(["Fire"], ["Fire"]) is True


def test_one_guess_hits_one_of_two_truths():
    assert is_right(["Fire"], ["Fire", "Explosion"]) is True


def test_one_guess_misses_two_truths():
    assert is_right(["Fire"], ["Chemical", "Explosion"]) is False


def test_one_guess_misses_one_truth():
    assert is_right(["Fire"], ["Chemical"]) is False


def test_macro_f1():
    guesses = [["Fire"], ["Fire"], ["Choking"], ["Chemical"]]
    truths = [["Fire", "Injuries"], ["Choking"], ["Choking"], ["Chemical"]]
    assert round(macro_f1(guesses, truths), 3) == 0.583


def test_macro_f1_perfect_guesses_give_one():
    guesses = [["Fire"], ["Choking"], ["Chemical"]]
    truths = [["Fire"], ["Choking"], ["Chemical"]]
    assert macro_f1(guesses, truths) == 1.0
