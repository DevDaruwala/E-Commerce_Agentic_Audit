"""Tests for content_word_count, is_low_info and flag_low_info."""
import pandas as pd
import pytest

from boxes.preprocessing import content_word_count, flag_low_info, is_low_info

DINOSAUR = "Set consisting of a toy dinosaur with glued-on eyes and a charging cable. Size of toy dinosaur: 32 cm."


@pytest.mark.parametrize("category, product, description, expected", [
    ("Cosmetics", "Perfume", "Eau de parfum, 35 ml.", 2),            # "eau", "parfum"
    ("Cosmetics", "Shower cream", "Shower cream, 250 ml.", 0),       # only the product and a unit
    ("Toys", "Soft toy", DINOSAUR, 6),                               # dinosaur, glued, on, eyes, charging, cable ("toy" is in the product)
    ("Motor vehicles", "Lorry", "Lorry", 0),
    ("Cosmetics", "Perfume", "", 0),                                 # empty description
    ("Cosmetics", "Perfume", None, 0),                               # missing description
    ("Cosmetics", "Perfume", "Perfume 50 ml", 0),                    # number and unit only
    ("Toys", "Toy", "Children's toy", 1),                            # "children"; the lone "s" is dropped
])
def test_content_word_count(category, product, description, expected):
    assert content_word_count(category, product, description) == expected


def test_category_words_are_known_words():
    # "cosmetics" is in the category, so it adds nothing.
    assert content_word_count("Cosmetics", "Perfume", "Cosmetics perfume") == 0


def test_is_low_info_uses_the_threshold():
    assert is_low_info("Cosmetics", "Perfume", "Eau de parfum, 35 ml.", max_words=2) is True
    assert is_low_info("Cosmetics", "Perfume", "Eau de parfum, 35 ml.", max_words=1) is False
    assert is_low_info("Toys", "Soft toy", DINOSAUR, max_words=2) is False


def test_flag_low_info_adds_a_column_and_keeps_is_thin():
    df = pd.DataFrame({
        "category": ["Motor vehicles", "Toys"],
        "product": ["Lorry", "Soft toy"],
        "description": ["Lorry", DINOSAUR],
        "is_thin": [True, False],
    })
    flagged, counts = flag_low_info(df, max_words=2)
    assert flagged["is_low_info"].tolist() == [True, False]
    assert flagged["is_thin"].tolist() == [True, False]      # untouched
    assert "is_low_info" not in df.columns                   # the input is not changed
    assert counts == {"rows_checked": 2, "low_info_flagged": 1}
