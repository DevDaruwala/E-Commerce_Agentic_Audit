"""Tests for the extra-text recipes (no embedding needed)."""
from boxes.text_fields import FIELDS, make_text


def test_make_text_joins_the_filled_fields_in_order_and_skips_missing_ones():
    alert = {"category": "Toys", "product": "Soft toy", "name": "Turtle", "brand": None,
             "country_of_origin": "", "description": "Soft cuddly toy."}
    assert make_text(alert, FIELDS["with_name"]) == "Toys. Soft toy. Turtle. Soft cuddly toy."
    assert make_text(alert, FIELDS["with_details"]) == "Toys. Soft toy. Turtle. Soft cuddly toy."   # brand and origin are empty


def test_make_text_adds_brand_and_origin_when_they_are_there():
    alert = {"category": "Machinery", "product": "Saw blade", "name": "Chain saw 125", "brand": "Proline",
             "country_of_origin": "Poland", "description": "Chained saw."}
    assert make_text(alert, FIELDS["with_details"]) == "Machinery. Saw blade. Chain saw 125. Proline. Poland. Chained saw."


def test_the_answer_fields_are_never_used():
    forbidden = {"risk_description", "risk_types", "law_names", "standard_codes", "notifying_country",
                 "barcode", "batch_number", "case_number"}
    assert forbidden.isdisjoint({f for fields in FIELDS.values() for f in fields})
