import pytest
from pydantic import ValidationError

from boxes.schemas import ProductInput

# The real dev alert 12094 (the dinosaur), used by every test below.
DESCRIPTION = "Set consisting of a toy dinosaur with glued-on eyes and a charging cable. Size of toy dinosaur: 32 cm."


def test_good_product_passes_and_texts_are_unchanged():
    product = ProductInput(category="Toys", product="Soft toy", description=DESCRIPTION)
    assert product.category == "Toys"
    assert product.product == "Soft toy"
    assert product.description == DESCRIPTION


def test_empty_product_fails():
    with pytest.raises(ValidationError, match="product must not be empty"):
        ProductInput(category="Toys", product="", description=DESCRIPTION)


def test_product_of_only_spaces_fails():
    with pytest.raises(ValidationError, match="product must not be empty"):
        ProductInput(category="Toys", product="   ", description=DESCRIPTION)


def test_missing_field_fails():
    with pytest.raises(ValidationError):
        ProductInput(category="Toys", product="Soft toy")


def test_extra_answer_field_fails():
    # The answers must never enter the form (data leakage).
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProductInput(category="Toys", product="Soft toy", description=DESCRIPTION, risk_types=["Choking"])


def test_text_with_spaces_is_not_changed():
    # The form checks, it does not clean: the spaces stay.
    product = ProductInput(category="Toys", product=" Soft toy ", description=DESCRIPTION)
    assert product.product == " Soft toy "


# ---------------------------------------------------------------------------
# Box 2: RiskAssessment and DangerClaim
# ---------------------------------------------------------------------------
from boxes.schemas import DangerClaim, RiskAssessment, load_dangers, load_laws


def dino_claim(**changes):
    """The dinosaur's Choking claim (product evidence). Tests change one thing at a time."""
    fields = dict(
        danger="Choking",
        evidence_type="product",
        quote="glued-on eyes",
        laws=["Toy Safety Directive"],
        why="Glued-on eyes can come off. A small child may put them in the mouth and choke.",
        what_to_check="pull test on the eyes",
    )
    fields.update(changes)
    return fields


def test_dinosaur_assessment_passes():
    a = RiskAssessment(status="ok", dangers=[dino_claim()])
    assert a.dangers[0].danger == "Choking"
    assert a.dangers[0].quote == "glued-on eyes"


def test_loaders_read_the_files():
    assert len(load_dangers()) == 17
    assert "Other" not in load_dangers()
    assert len(load_laws()) == 32


@pytest.mark.parametrize("bad", ["Toxic", "Other"])
def test_danger_not_in_codebook_fails(bad):
    with pytest.raises(ValidationError):
        DangerClaim(**dino_claim(danger=bad))


def test_same_danger_twice_fails():
    with pytest.raises(ValidationError, match="claimed twice"):
        RiskAssessment(status="ok", dangers=[dino_claim(), dino_claim()])


@pytest.mark.parametrize("quote", [None, "", "   "])
def test_product_without_quote_fails(quote):
    with pytest.raises(ValidationError, match="needs a quote"):
        DangerClaim(**dino_claim(quote=quote))


def test_pattern_without_neighbour_ids_fails():
    with pytest.raises(ValidationError, match="neighbour id"):
        DangerClaim(**dino_claim(evidence_type="pattern", quote=None))


def test_pattern_with_neighbour_ids_passes():
    claim = DangerClaim(**dino_claim(evidence_type="pattern", quote=None, neighbour_ids=[774, 1880]))
    assert claim.neighbour_ids == [774, 1880]


def test_unknown_law_fails():
    with pytest.raises(ValidationError):
        DangerClaim(**dino_claim(laws=["Made-up Act"]))


def test_empty_laws_passes():
    assert DangerClaim(**dino_claim(laws=[])).laws == []


def test_empty_why_fails():
    with pytest.raises(ValidationError, match="why must not be empty"):
        DangerClaim(**dino_claim(why="  "))


def test_extra_field_fails_on_both_forms():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DangerClaim(**dino_claim(confidence=0.9))
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RiskAssessment(status="ok", dangers=[dino_claim()], risk_types=["Choking"])


def test_ok_without_dangers_fails():
    with pytest.raises(ValidationError, match="needs at least one danger"):
        RiskAssessment(status="ok", dangers=[])


def test_not_enough_information_without_dangers_passes():
    assert RiskAssessment(status="not_enough_information").dangers == []


def test_not_enough_information_with_a_danger_fails():
    with pytest.raises(ValidationError, match="must have no dangers"):
        RiskAssessment(status="not_enough_information", dangers=[dino_claim()])
