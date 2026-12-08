# S6 notes: decisions from the planning chat (2026-12-07)

Read this together with `PROJECT_CONTEXT.md`. It records what was decided in a
planning chat during S6, so Claude Code can continue from here.
Plain language. Dev writes the spec and a prediction before anything runs.

---

## 1. GenAI concepts checked (for LEARNING_LOG.md)

Dev writes the S6 entries himself. These corrections were agreed:

- **LLM:** trained on huge amounts of text to guess the next piece of text. It does
  not look facts up, so it can be confidently wrong. That is why we give it evidence.
- **Tokens:** about 3/4 of a word in English. Limits, cost and quota are all counted
  in tokens, both what we send and what comes back.
- **Context window:** the most text (in tokens) the model can see in ONE call:
  system prompt + user prompt + documents + any history + the reply. Not "parallel".
- **System prompt:** the standing job description (role, rules, output format).
  Same for every call. In Gemini's Python library: `system_instruction`.
  **User prompt:** this call's task (the candidate product + its 5 neighbours).
- **Temperature:** randomness. We use 0 to 0.2 for consistent answers.
- **Structured output:** the reply comes in a fixed shape (JSON) that code can read.
  Still validate it with Pydantic; on failure, retry or mark as failed.
- **API key and quota are two things:** the key says who is calling (keep it in `.env`,
  `.env` in `.gitignore`); the quota is how much we may use (free Gemini tier).
  Going over it gives error 429, which we handle by waiting and retrying.
- **New:** every call starts from zero (no memory between calls, not even inside one
  chat; chat apps resend the whole history). **Max output tokens** too low = reply cut
  off mid-JSON. Errors are normal, so the code must expect them.

## 2. Decisions

### 2.1 The neighbours' answers ARE given to Gemini (this is not leakage)
The user prompt holds the candidate (ProductInput, 3 fields) plus 5 neighbours with:
`alert_id, category, product, name, description, risk_types, risk_description, law_names`.

- Drop `brand` (noise; it can make Gemini match on brand instead of product).
- Add `alert_id` so Gemini can cite which neighbour it used.
- Label the block in the prompt as **"PAST CASES (evidence, not the answer)"**.

Leakage means the CANDIDATE's own answer reaches the input. ProductInput blocks that.
Rules that keep this leak-free:
1. Neighbours come only from the **library** split (never dev or test).
2. Near-copies inflate scores: report alerts with `same_words_in_library = True`
   as their own group.
3. Specifics must not jump across: if a neighbour says "contains BMHCA", Gemini may
   only say "neighbour #id was flagged for BMHCA, check the ingredients", never
   "this product contains BMHCA".
4. Gemini's training may already contain public Safety Gate alerts. That is
   memorisation leakage, tested in S7. It is unrelated to call memory.

### 2.2 Evidence must be shown for every danger
Problem found: many descriptions hold no clue to the danger (e.g. 12123
"Eau de parfum, 35 ml." -> Chemical, BMHCA). The inspector knew from the ingredient
list on the box, which is not in our input. No system can find it in the text.
The real risk is Gemini **inventing specifics**, not getting the label wrong
(the neighbours will likely say Chemical).

Two kinds of evidence:
- **product evidence:** words in THIS description point to the danger
  (dinosaur: "glued-on eyes" -> Choking)
- **pattern evidence:** similar past alerts were flagged for it
- neither -> say "not enough information", do not guess

Planned shape (to finalise when designing RiskAssessment, Plan Mode first):

```python
# One danger the analyst claims, with the proof behind it
class DangerClaim(BaseModel):
    danger: str                                   # must be a codebook label
    evidence_type: Literal["product", "pattern"]  # where the proof comes from
    quote: str | None = None                      # exact words from the description (if "product")
    neighbour_ids: list[int] = []                 # past alerts used as proof (if "pattern")
    what_to_check: str                            # what a human should look at, e.g. "ingredient list"
```

Pydantic should reject a claim with neither a quote nor neighbour ids.
Promptbook rule: **no invention**: only name a substance, part or defect that
appears in the input.

### 2.3 Score in groups in S7 (same pipeline for all)
Every dev alert runs the same pipeline (neighbours + Gemini). Only the REPORT is
split: clue in description vs no clue, and near-copy vs not.

**Finding from the 50-alert sample:** `is_thin` only catches near-empty text
("Lorry", "Passenger car."). It is `False` for "Eau de parfum, 35 ml." and
"Shower cream, 250 ml.". So `is_thin` does NOT mean "no danger clue".
We need a new flag, `clue_in_description` (yes / partly / no). Hand-label it on the
50 sample first; later decide how to get it for all dev alerts (e.g. a word list).

### 2.4 Chemical comes in two kinds
- **Label cases:** the banned substance is printed in the ingredient list
  (cosmetics; BMHCA's label name is "Butylphenyl Methylpropional", banned in EU
  cosmetics since 1 March 2022). Inspector text says "according to the list of
  ingredients".
- **Lab cases:** only a lab test finds it (e.g. lead in jewellery, banned softeners
  in plastic toys). Never visible in any description.

Measure the split in the library: count Chemical risk texts mentioning
"list of ingredients"/"labelling" vs "laboratory"/"analysis". Write a prediction first.

### 2.5 Later (S8): optional ingredients field + banned-substance lookup
For real listings that show ingredients, a plain Python lookup against the EU banned
cosmetic substances list finds label cases for certain (rule, not AI guess).
Test it on the real-listing set, not on RAPEX.
**Trap:** never extract ingredients from `risk_description` as input. That is leakage.

## 3. The codebook

Industry name: **annotation guidelines**. The same text goes into Gemini's system
prompt, so anything vague for a human is vague for Gemini. Keep entries short (tokens).

Official source: Commission Decision (EU) 2019/417 risk assessment guidelines
(carried over in Delegated Regulation (EU) 2024/3173). It gives **injury scenarios**
(hazard -> how it happens -> injury), not definitions of our 18 labels. Use it as the
backbone idea and a README citation (about 30 minutes); write the label definitions
from the inspectors' risk texts.

### 3.1 What the 50-alert sample holds
- 17 of 18 labels appear. **Other** has 0 (it also never appears in dev).
- Rare in the sample (2 each): Health risk / other, Microbiological, Damage to sight,
  Drowning, Cuts.
- 19 of 50 have more than one danger (38%, vs 11% overall). The sample is not
  representative, so do not use it to estimate rates.
- All 4 pyrotechnics alerts carry the same bundle:
  Burns; Damage to hearing; Fire; Injuries.
- Only 2 are `is_thin`; 8 have `same_words_in_library = True`.

### 3.2 Steps
1. **Reading pass on the 50 rows.** Next to `my_notes`, fill:
   - `clue_words`: exact words in the description that point to the danger (or empty)
   - `clue_in_description`: yes / partly / no
   - `cause_phrase`: the inspector's cause in a few words ("small parts detach")
   - `confused_with`: labels it could be mistaken for
2. **Write the confusable groups first:**
   - Choking / Suffocation / Asphyxiation / Strangulation (inside the airway,
     covered from outside, lack of air, pressure on the neck: check against texts)
   - Fire / Burns / Electric shock
   - Chemical / Environment / Health risk / other
   - Injuries / Cuts
   - Entrapment / Drowning
3. **Rare labels:** pull 3 to 5 **library** alerts each and read them.
4. **Entries:** definition, counts, does not count, confused with, often paired with,
   1 to 2 examples. **Examples come from the library**, never the 50 dev alerts
   (those are excluded from S7 scoring).
5. **Self-test:** take 10 other library alerts, hide the answer columns, label them
   using only the codebook, compare. Where you disagree with the inspector, the
   entry is unclear: fix it. Then save as **v1**. Changing it later changes scores,
   so version it.
6. **Decision on "Other":** recommended NOT allowed for Gemini in v1 (0 in dev,
   cannot be scored, no meaning). Write the reason in the codebook.

Example entry:

```yaml
- name: Choking
  definition: A small part, or the whole product, can get into a child's mouth
    and block the airway from the inside.
  counts: detachable eyes, buttons, small parts, magnets, stuffing, suction cups
  does_not_count: plastic bag over the face (Suffocation); cord around the neck (Strangulation)
  often_paired_with: [Chemical, Strangulation, Suffocation]
  examples: [<library alert ids>]
```

Suggested file: a YAML file the code can read, so the RiskAssessment allowed-danger
list comes from ONE place (decide the path in Plan Mode).

## 4. Next steps (in order)
1. Dev fills the reading-pass columns on `reports/codebook_sample_dev50.csv`.
2. Write codebook v1 (confusable groups first, then rare labels with library examples).
3. RiskAssessment form with DangerClaim (evidence rules above).
4. get_neighbours (library only, fields from 2.1), placeholder analyst, promptbook
   (no-invention rule), one real Gemini call, run_pipeline_one.
5. Before S7: measure clue / no-clue and near-copy counts on dev, and the Chemical
   label-vs-lab split. Predictions first.
