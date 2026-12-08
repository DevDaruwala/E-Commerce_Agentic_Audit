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

---

## 5. S7 Block 3 decisions (2026-12-08): RiskAssessment v2, router, prompt B

Code: `boxes/schemas_v2.py`, `boxes/analyst_v2.py`, `tools/check_v2.py`. v1 (`boxes/schemas.py`,
`boxes/analyst.py`, last night's runs) is not touched and still works. Why: I-25 (reports/INVESTIGATION.md)
says the right risk type is among the 5 neighbours for 0.934 of dev alerts but the vote picks it for 0.813
(Fire: 0.80 among the neighbours, 0.09 picked). The job is to choose better among the 5, not to search.

**Two forms.**
- `LLMAnswer` is all the LLM fills in. Field order is the thinking order: danger, neighbour_ids,
  neighbour_quote, candidate_quote (may be empty), match (yes/partly), match_reason, laws, why,
  what_to_check. Plus a `dropped` list: danger, neighbour_ids, neighbour_quote, drop_reason.
- `RiskAssessmentV2` is the final answer: the same fields PLUS status, decided_by (vote/llm) and
  evidence_type (product/pattern) per danger. **The CODE fills those three; the LLM never does.**
  evidence_type follows candidate_quote: filled = product, empty = pattern.

**Router (a conditional edge after the neighbours).** All 5 neighbours have the same SET of risk types ->
vote route, no LLM call; the code fills the form (decided_by vote, match yes, neighbour_quote = first
sentence of the closest neighbour's risk text, evidence_type pattern, why = "All 5 similar past cases were
flagged for this.", laws counted over the neighbours). Any disagreement, even 4 against 1 -> LLM route.
Edge cases (Dev's decision): an agreed set that is empty or contains "Other" (not an allowed label) goes to
the LLM. A closest neighbour with no risk text also goes to the LLM (nothing to quote).

**Prompt B (LLM route).** For each risk type in at least one neighbour: (a) copy the exact words of that
neighbour's cause into neighbour_quote, (b) if the description has words that point to it the LLM MUST copy
them into candidate_quote, (c) keep it (yes/partly) or drop it with a drop_reason.

**The drop rule.** Drop ONLY when the description shows the cause cannot apply (example: "no batteries").
"Not mentioned" is NOT a reason to drop: keep it with match "partly". This is the answer to Fire: the vote
loses Fire because common labels outvote it, so a risk type from the neighbours must not be thrown away just
because the description is silent.

**Code checks and repairs.**
- Retry (hard): a neighbour_quote that is not in the risk text of the neighbours it lists (extra spaces
  ignored, capitals count), or a neighbour id that is not among the 5.
- Repair (soft, never rejected): a candidate_quote that is not in the description is emptied; the same
  danger twice is merged into one (ids and laws joined, stronger match wins, first entry's texts stay);
  no kept danger -> status not_enough_information.
- Every repair is counted per alert: `repairs = {fake_quote_emptied, merges, retries, skipped}` (state + log line).

**Five changes added when the plan was approved (2026-12-08).**
1. Quote matching (neighbour_quote and candidate_quote) ignores capitals and punctuation at the two ends of
   the quote, after squeezing spaces. Punctuation inside a quote still has to match.
2. The kept dangers are sorted: match "yes" before "partly", otherwise the LLM's order. The first danger is
   the scorecard's "one guess".
3. hard_check: every kept and dropped danger must be among the risk types of at least one neighbour it cites.
   If not, it is an error and gets the retry.
4. `skipped` is counted: risk types the 5 neighbours have that are in neither `dangers` nor `dropped`
   ("Other" never counts). Logged with the other repair counts. No retry for it.
5. The check run removes the library alert itself AND every member of its twin_group from its neighbours.

**One retry.** A broken answer (form error or failed check) goes back to the LLM ONCE with the exact error
message. Still broken -> recorded as failed (assessment None, error kept). Never a third call.

**Not decided yet (Block 4):** no dev run and no scoring so far. The "cost decision" named in the task is
not written in BUILD_LOG.md, so it was not used.

### 5.1 Round 2 changes after the first check run (2026-12-08)

The first check run (qwen2.5:7b, 6 alerts) showed: a failed form (two neighbours' sentences glued into one
quote), invented details in match_reason / why, "yes" given with no proof, empty laws, and a true risk type
(Environment on the LED chain) skipped. Focus in S7 is RISK TYPE; laws are a placeholder until S8.

1. **Quotes, danger by danger.** The LLM reads only the neighbours that have that danger and copies ONE exact
   sentence from ONE of them into neighbour_quote (the one whose cause fits the candidate best; if equal, the
   closest). neighbour_ids may list all neighbours with that danger. hard_check: the quote must be inside ONE
   cited neighbour that has the danger. If its sentences are real but come from different neighbours, the retry
   message is exactly: "Your neighbour_quote mixes sentences from different neighbours. Copy ONE sentence from
   ONE neighbour's note, exactly." Any other bad quote gets "... Copy ONE sentence from ONE neighbour's note, exactly."
2. **No proof, no "yes".** match "yes" with an empty candidate_quote is repaired to "partly" and counted as
   `yes_downgraded` (after fake candidate quotes are emptied). The vote route keeps its "yes" (all 5 agree).
3. **Laws out of the LLM form.** `laws` is no longer in LLMAnswer. The code fills it per danger from the law_names of
   the cited neighbours that HAVE that danger (most common first, closed list only). A PLACEHOLDER until the S8
   rulebook. Law scores are reported, not tuned.
4. **Checklist.** The user prompt ends with "Check each of these: <every risk type in the 5 neighbours except
   Other>. Each must appear in dangers or dropped." The `skipped` count stays (no retry).
5. **No invented details.** Prompt rule: "In match_reason and why, describe the product only with words from its
   description or from the neighbour_quote."

Repair counts per alert are now `{fake_quote_emptied, merges, yes_downgraded, retries, skipped}`.

### 5.2 Known issue for the S9 reviewer: free-text invention
The code can check quotes (they must exist) but not the free text. `match_reason`, `why`, `what_to_check` and
`drop_reason` can still name details that are in neither the description nor the neighbour_quote. Seen in the check
runs: "ribbed surface" (rattle), "laser beam" / "rotating LED light source" (projector), "lacks a safety guard"
(pin nailer). Also seen: qwen drops a risk type with "the description does not mention X", which the drop rule
forbids. Neither is caught by code. The S9 reviewer must check free text against the description.

### 5.3 Check run 2 against run 1 (qwen2.5:7b, same 6 alerts, 322 tests pass)
- 12094 failed both times (run 1 glued two neighbours' sentences; run 2 paraphrased a sentence that is in no neighbour).
- Qwen filled candidate_quote in 0 of 8 kept dangers in run 2 (so every LLM-route "yes" was downgraded).
- 5713: the true risk type (Environment) was skipped in run 1 and dropped in run 2; the checklist removed the skip, not the miss.
- First listed risk type correct: 4 of 6 in both runs.

### 5.4 Round 3 changes (2026-12-08): drops need proof, sentence ids

1. **Drop needs proof.** Every dropped risk type carries a `candidate_quote` (field required, may be empty): words from the
   description that show the cause cannot apply (e.g. "no batteries"). If it is empty or not really in the description, the
   CODE moves the risk type back to `dangers` as match "partly" (pattern evidence, fixed texts written by the code) and counts
   `drop_undone`. A drop that was already kept is not duplicated.
2. **Sentence ids instead of copying.** The user prompt numbers every sentence of each neighbour's risk text like `[774-2]`
   (one splitter, `split_sentences`, used by the prompt and by the code). The LLM writes only `neighbour_sentence_id` ("774-2");
   the CODE fills `neighbour_quote` with the exact sentence and adds that neighbour to `neighbour_ids`. An id that does not exist,
   or a sentence from a neighbour without that risk type, is an error and gets the one retry with the exact message.
   `neighbour_quote` is no longer an LLM field (it is a code-filled field of the final form).

Repair counts per alert: `{fake_quote_emptied, merges, yes_downgraded, drop_undone, retries, skipped}`.

Check run 3 (qwen2.5:7b, same 6 alerts, 330 tests pass): no failed forms and no retries; qwen again filled candidate_quote in 0 kept
risk types and gave no proof for any drop, so every drop was undone (12005: 1, 10107: 3). 5713 kept only Chemical and skipped
Environment, Electric shock and Fire (3 skipped). First listed risk type right for 5 of 6.

### 5.5 Round 4 (2026-12-08): read the product first, point at description pieces

- The code cuts the candidate description into numbered pieces (at commas, " with ", " and ", sentence ends) shown as [D1], [D2] ...
  (`split_pieces`; every piece is an exact piece of the text).
- `LLMAnswer` starts with `product_clues` (piece ids that could point to a danger, may be empty). In every danger and dropped item
  `candidate_quote` is replaced by `candidate_piece_ids`. The CODE fills `candidate_quote` with the exact pieces and the final form
  keeps `product_clues`, `candidate_piece_ids` and `candidate_quote`. Unknown piece ids (in product_clues or any item) are an error
  with the exact message and get the one retry.
- Because the LLM no longer writes quotes, `fake_quote_emptied` cannot happen and was removed from the counts. Counts now:
  `{merges, yes_downgraded, drop_undone, retries, skipped}`. `quote_in` (loose quote matching) was removed with it.
- Check run 4 (qwen2.5:7b, 337 tests pass): no failed forms, no retries. product_clues were filled for all 5 LLM-route alerts, but
  qwen put piece ids into `candidate_piece_ids` of NONE of the 10 kept risk types (it found "glued-on eyes" in product_clues on the
  dinosaur and still left the Choking item empty). One drop got real proof (2013 Injuries, piece D2). 5713 now keeps the true
  Environment as its 2nd risk type; the first one is still Chemical.

### 5.6 Round 5 (2026-12-08): product_clues become pairs

- `product_clues` is now a list of `{piece, risk_type}` pairs (the ONE codebook risk type a description piece is about: it points to it
  or shows its cause cannot apply). `candidate_piece_ids` is no longer an LLM field: the CODE fills each danger's `candidate_piece_ids`
  and `candidate_quote` from the pairs of that risk type, and a dropped item's proof the same way (no pair = no proof = `drop_undone`).
- A pair whose risk type is not in the neighbours' checklist is ignored and counted as `clue_ignored`. An unknown piece id in a pair is an
  error with the exact message and gets the one retry. The final form keeps the pairs that were used (clean ids, no repeats).
- Counts: `{clue_ignored, merges, yes_downgraded, drop_undone, retries, skipped}`. 344 tests pass.
- Check run 5 (qwen2.5:7b): the pairs fixed the linking. The first risk type of all 5 LLM-route alerts has piece ids and a `yes`
  (run 4: 0 of 10 kept risk types had piece ids). No failed forms, no retries, clue_ignored 0. New weakness: the code cannot judge whether a
  clue piece is a real clue. 10107 got `yes` for Injuries from "Product sold online" and "in particular via Amazon."; 2013 got `yes` for Choking from
  "a handle made of wood.". Qwen gave no drop proof at all in this run (12005: 1 and 10107: 3 drops undone).

### 5.7 Round 6 (2026-12-08): noise removed before the pieces are numbered

- `split_pieces` first drops text that never points to a danger, so it never gets a [D..] number: a sentence that starts like
  "Product sold online, in particular via ..." (also "Sold online."), and pieces with "in particular via", "ASIN", "identification number" or
  "unique identifier". The word list is two short tuples in `boxes/analyst_v2.py` (`NOISE_SENTENCES`, `NOISE_PIECES`): add a pattern there when a new kind
  of noise shows up. The input description itself is not changed. If nothing is left, the prompt says so and product_clues must be empty.
- Check run 6 (qwen2.5:7b): the noise no longer appears as proof (10107 used it for Injuries in run 5). The weak-proof problem moves to other trivial
  pieces: 10107 now proves Injuries with "Micro headless pin nailer in black" and keeps a drop of Electric shock with the proof "orange.". The code
  cannot judge relevance: that is for the S9 reviewer. 352 tests pass.

### 5.8 Run 7 (2026-12-08): qwen3:8b (thinking OFF) against qwen2.5:7b, same pipeline

- Only the model changed: `make_qwen_v2(model, thinking)` and `tools/check_v2.py --model` (thinking=False for qwen3; qwen2.5 has no thinking mode).
  qwen3:8b was already pulled. Both models run with temperature 0, 8,192-token window.
- Same 6 alerts: no failed forms, no retries for either model; first listed risk type right 5 of 6 for both (5713: Chemical first, the true Environment 2nd).
- qwen3 skipped no risk type on any alert (qwen2.5 skipped one on 12094, 2013 and 5713) and gave Environment a `yes` on 5713; it is about 3.7 times slower
  (about 48 s against 13 s per LLM-route alert). Free-text invention remains for both ("rotating LED light source", "lacks a functional chain brake mechanism").
