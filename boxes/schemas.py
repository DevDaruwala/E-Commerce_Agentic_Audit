"""The forms of the pipeline (S6).

Box 1: ProductInput. The form for ONE product that goes into the pipeline.
Box 2: RiskAssessment (with DangerClaim). The form for the answer that comes out.
"""
from pathlib import Path
from typing import Literal

import yaml

# BaseModel is pydantic's "form": a class whose fields are checked when you fill it in.
# ConfigDict sets the rules of the whole form. field_validator adds our own check to a field.
# model_validator checks the whole form at once (rules that look at several fields together).
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

KNOWLEDGE = Path(__file__).resolve().parent.parent / "knowledge"


def load_dangers() -> tuple[str, ...]:
    """The allowed dangers, read from the codebook. The only place they are written down."""
    with open(KNOWLEDGE / "codebook_v1.yaml") as f:
        codebook = yaml.safe_load(f)
    return tuple(label["name"] for label in codebook["labels"])


def load_laws() -> tuple[str, ...]:
    """The allowed law names: the closed list found in the library (knowledge/law_names.yaml).
    Made once by tools/make_law_list.py."""
    with open(KNOWLEDGE / "law_names.yaml") as f:
        return tuple(yaml.safe_load(f)["law_names"])


# A Literal is "one of these exact values". Building it from the files means pydantic rejects
# anything else AND writes the allowed list into the JSON schema that Gemini will see.
Danger = Literal[load_dangers()]
LawName = Literal[load_laws()]


class ProductInput(BaseModel):
    """One product, as the pipeline receives it: category, product and description.

    It never holds the answers (risk types, risk description, laws). Both the neighbour
    search and Gemini get their product from this form.

    Real example: dev alert 12094
      ProductInput(category="Toys", product="Soft toy",
                   description="Set consisting of a toy dinosaur with glued-on eyes ...")

    Rules we agreed:
      1. a field is missing                  -> error
      2. a field is empty or only spaces     -> error ("product must not be empty")
      3. an extra field (like risk_types)    -> error, never quietly ignored
      4. all three fine                      -> the object, with the texts unchanged
    """

    # "extra='forbid'" is rule 3: any field that is not listed below is an error.
    model_config = ConfigDict(extra="forbid")

    # The three fields. They have no default value, so each one is required (rule 1).
    # "str" means the value must be text. Pydantic stops a number or None for us.
    category: str
    product: str
    description: str

    # This check runs for each of the three fields, after pydantic has seen it is text.
    @field_validator("category", "product", "description")
    @classmethod
    def must_not_be_empty(cls, value: str, info) -> str:
        # strip() removes spaces at both ends, so "   " becomes "" and counts as empty (rule 2).
        if value.strip() == "":
            # info.field_name is the name of the field being checked, e.g. "product".
            raise ValueError(f"{info.field_name} must not be empty")
        # Rule 4: we give back the ORIGINAL value, not the stripped one, so nothing changes.
        return value


class DangerClaim(BaseModel):
    """ONE danger the analyst claims, with the proof behind it.

    Rules:
      1. danger is not in the codebook (e.g. "Toxic", "Other")  -> error
      2. evidence_type "product" without a quote                -> error
      3. evidence_type "pattern" without neighbour ids          -> error
      4. a law name that is not in the library's list           -> error
      5. why or what_to_check empty                             -> error
      6. an extra field                                         -> error
    """

    model_config = ConfigDict(extra="forbid")

    danger: Danger
    # "product": the proof is in THIS description. "pattern": similar past alerts had it.
    evidence_type: Literal["product", "pattern"]
    quote: str | None = None  # exact words from the description (for "product")
    neighbour_ids: list[int] = []  # past alerts used as proof (for "pattern")
    laws: list[LawName] = []  # filled from the neighbours for now; the rulebook check is S8
    why: str  # one or two plain sentences, like an inspector's risk note
    what_to_check: str  # what a human should look at, e.g. "ingredient list"

    @field_validator("why", "what_to_check")
    @classmethod
    def must_not_be_empty(cls, value: str, info) -> str:
        if value.strip() == "":
            raise ValueError(f"{info.field_name} must not be empty")
        return value

    @model_validator(mode="after")
    def proof_must_match_evidence_type(self):
        if self.evidence_type == "product" and not (self.quote and self.quote.strip()):
            raise ValueError("evidence_type 'product' needs a quote from the description")
        if self.evidence_type == "pattern" and not self.neighbour_ids:
            raise ValueError("evidence_type 'pattern' needs at least one neighbour id")
        return self


class RiskAssessment(BaseModel):
    """The analyst's answer for ONE product: a status and the list of proven dangers.

    Rules:
      1. status "ok" with no dangers                          -> error
      2. status "not_enough_information" with any danger      -> error
      3. the same danger twice                                -> error
      4. an extra field                                       -> error
      (each danger is checked by DangerClaim)
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "not_enough_information"]
    dangers: list[DangerClaim] = []

    @model_validator(mode="after")
    def status_must_match_dangers(self):
        if self.status == "ok" and not self.dangers:
            raise ValueError("status 'ok' needs at least one danger")
        if self.status == "not_enough_information" and self.dangers:
            raise ValueError("status 'not_enough_information' must have no dangers")
        names = [claim.danger for claim in self.dangers]
        if len(names) != len(set(names)):
            raise ValueError("the same danger is claimed twice")
        return self
