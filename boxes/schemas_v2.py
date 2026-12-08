"""The forms of S7 Block 3: RiskAssessment v2.

Two forms, so that nobody fills in what it should not:

  LLMAnswer          what the LLM fills in (fields in THINKING order). The LLM never copies text: it points.
                     It writes sentence ids (like "774-2") for the neighbour and, for the description,
                     clue pairs (piece id + the ONE risk type it is about). The CODE fills in the exact words.
  RiskAssessmentV2   the final answer: the LLM's fields PLUS what only the CODE fills in
                     (status, decided_by, neighbour_quote, candidate_quote, laws, evidence_type).

v1 (boxes/schemas.py: DangerClaim, RiskAssessment) is not touched, so last night's runs stay readable.
The words: the data and the story say "risk type"; the forms still call it "danger".
"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# The allowed risk types and law names come from the same files as v1 (one source of truth).
from boxes.schemas import Danger, LawName


def _must_not_be_empty(value: str, info) -> str:
    """Shared check: a text field that is empty or only spaces is an error."""
    if value.strip() == "":
        raise ValueError(f"{info.field_name} must not be empty")
    return value


# ---------------------------------------------------------------------------
# What the LLM fills in
# ---------------------------------------------------------------------------
class Clue(BaseModel):
    """ONE clue: a description piece ("D2") and the ONE risk type it is about (a codebook name).

    The piece says something about that risk type: it points to it, or it shows the cause cannot apply
    (for example the piece "No batteries" for Electric shock). The CODE turns the clues into each risk
    type's candidate_piece_ids.
    """

    model_config = ConfigDict(extra="forbid")

    piece: str
    risk_type: Danger

    @field_validator("piece")
    @classmethod
    def not_empty(cls, value: str, info) -> str:
        return _must_not_be_empty(value, info)


class LLMDanger(BaseModel):
    """ONE risk type the LLM keeps, in thinking order.

    Rules:
      1. danger not in the codebook                               -> error
      2. no neighbour id, or neighbour_sentence_id empty          -> error
      3. match is not "yes" or "partly"                           -> error
      4. match_reason, why or what_to_check empty                 -> error
      5. an extra field (status, decided_by, evidence_type, laws, neighbour_quote, candidate_piece_ids ...) -> error
    """

    model_config = ConfigDict(extra="forbid")

    # The order of these fields is the order the model writes them: do not reorder.
    danger: Danger
    neighbour_ids: list[int] = Field(min_length=1)   # the past cases that had this risk type
    neighbour_sentence_id: str                       # the ONE sentence that shows the cause, like "774-2"
    match: Literal["yes", "partly"]                  # does the candidate share the cause? ("yes" needs a clue pair)
    match_reason: str                                # one short sentence
    why: str                                         # one short sentence, like an inspector's note
    what_to_check: str                               # what a human should look at

    @field_validator("neighbour_sentence_id", "match_reason", "why", "what_to_check")
    @classmethod
    def not_empty(cls, value: str, info) -> str:
        return _must_not_be_empty(value, info)


class LLMDropped(BaseModel):
    """ONE risk type the LLM looked at and dropped.

    A drop needs PROOF: a clue pair (in product_clues) for this risk type whose piece shows the cause cannot
    apply (for example the piece "no batteries" for Electric shock). With no such pair the CODE moves the risk
    type back to the kept list as "partly".
    """

    model_config = ConfigDict(extra="forbid")

    danger: Danger
    neighbour_ids: list[int] = Field(min_length=1)
    neighbour_sentence_id: str
    drop_reason: str

    @field_validator("neighbour_sentence_id", "drop_reason")
    @classmethod
    def not_empty(cls, value: str, info) -> str:
        return _must_not_be_empty(value, info)


class LLMAnswer(BaseModel):
    """Everything the LLM writes. It READS THE PRODUCT FIRST: product_clues is the first field.

    product_clues: pairs of a description piece ([D1], [D2] ...) and the ONE risk type it is about (may be empty).
    """

    model_config = ConfigDict(extra="forbid")

    product_clues: list[Clue] = []
    dangers: list[LLMDanger] = []
    dropped: list[LLMDropped] = []


# ---------------------------------------------------------------------------
# The final answer (the code fills the extra fields)
# ---------------------------------------------------------------------------
class DangerClaimV2(BaseModel):
    """A kept risk type in the final form. The code adds candidate_piece_ids, neighbour_quote, candidate_quote,
    laws and evidence_type.

    neighbour_quote: the exact sentence the neighbour_sentence_id points to (never typed by the LLM).
    candidate_quote: the exact description pieces the candidate_piece_ids point to (never typed by the LLM).
    laws: from the cited neighbours' law_names (a placeholder until the S8 rulebook); closed list only.
    Rule: evidence_type must agree with candidate_quote
      (filled -> "product": the proof is in THIS description; empty -> "pattern": similar past cases).
    """

    model_config = ConfigDict(extra="forbid")

    danger: Danger
    neighbour_ids: list[int] = Field(min_length=1)
    neighbour_sentence_id: str
    neighbour_quote: str                             # filled by the code
    candidate_piece_ids: list[str] = []              # filled by the code from the clue pairs
    candidate_quote: str = ""                        # filled by the code
    match: Literal["yes", "partly"]
    match_reason: str
    why: str
    what_to_check: str
    laws: list[LawName] = []                         # filled by the code
    evidence_type: Literal["product", "pattern"]     # filled by the code

    @field_validator("neighbour_sentence_id", "neighbour_quote", "match_reason", "why", "what_to_check")
    @classmethod
    def not_empty(cls, value: str, info) -> str:
        return _must_not_be_empty(value, info)

    @model_validator(mode="after")
    def evidence_type_matches_quote(self):
        has_quote = bool(self.candidate_quote.strip())
        if has_quote != bool(self.candidate_piece_ids):
            raise ValueError("candidate_piece_ids and candidate_quote must be filled together (the code fills the quote)")
        if has_quote and self.evidence_type != "product":
            raise ValueError("candidate_quote is filled, so evidence_type must be 'product'")
        if not has_quote and self.evidence_type != "pattern":
            raise ValueError("candidate_quote is empty, so evidence_type must be 'pattern'")
        return self


class DroppedV2(BaseModel):
    """A dropped risk type in the final form (it survived the proof check). The code adds both quotes."""

    model_config = ConfigDict(extra="forbid")

    danger: Danger
    neighbour_ids: list[int] = Field(min_length=1)
    neighbour_sentence_id: str
    neighbour_quote: str                             # filled by the code
    candidate_piece_ids: list[str] = Field(min_length=1)   # the proof: description pieces
    candidate_quote: str                             # filled by the code: the exact words of those pieces
    drop_reason: str

    @field_validator("neighbour_sentence_id", "neighbour_quote", "candidate_quote", "drop_reason")
    @classmethod
    def not_empty(cls, value: str, info) -> str:
        return _must_not_be_empty(value, info)


class RiskAssessmentV2(BaseModel):
    """The final answer for ONE product.

    Rules:
      1. status "ok" with no dangers                          -> error
      2. status "not_enough_information" with any danger      -> error
      3. the same danger twice                                -> error
      4. an extra field                                       -> error
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "not_enough_information"]      # filled by the code
    decided_by: Literal["vote", "llm"]                    # filled by the code
    product_clues: list[Clue] = []                        # the clue pairs the code used (vote route: [])
    dangers: list[DangerClaimV2] = []
    dropped: list[DroppedV2] = []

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
