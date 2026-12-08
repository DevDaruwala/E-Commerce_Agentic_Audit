# Project context: product risk analyst

Status on 2026-12-08. S6 done, S7 in progress (Block 3 done, Block 4 next). Owner: Dev, a data-science master's student and beginner coder.
Say "risk type" in prose (the code and forms still call it `danger`).

## Aim
Given a product description (category, product, description), predict how the product could hurt someone, explain why, and back it up with EU safety laws and similar past cases. It is a risk analyst ("worth a human look"), not a safe/unsafe detector. It is scored against real inspector reports.

## Dataset
EU Safety Gate (RAPEX) alerts: about 17,000 unsafe-product reports. Each has category, product, name, brand, description, country, risk types (18 kinds, e.g. Chemical, Injuries, Choking, Fire), a risk description, and laws. The risk types and laws are the answer key and are never part of an input.

| Part | Alerts | Used for |
|---|---|---|
| library | 11,913 (oldest 70%) | what the search looks in |
| dev | 1,658 | trying things |
| test | 3,370 (newest) | opened once, at the end |

Split by date, twins kept together.

## Done so far
- **S0-S5 (model chapter):** data cleaned and split, embeddings (bge) in ChromaDB, fixed scorecard (hit rate, macro-F1, bootstrap margins). Frozen baselines in `reports/SCOREBOARD.md`: the **vote** of the 5 neighbours (risk type hit 0.813, macro-F1 0.428) and **network A** (beats the vote only on law hit rate).
- **S6 (thin pipeline):** ProductInput and RiskAssessment forms, codebook v1 (`knowledge/codebook_v1.yaml`, "Other" not allowed), pipeline v1 (`boxes/analyst.py`), runs of qwen2.5:7b on all dev (risk type hit 0.686 against the vote's 0.813; law hit 0.508) and Gemini flash-lite on part of dev (`reports/S6_model_comparison.md`). v1 files and runs stay as they are.

## Investigation findings (why the pipeline changed)
- A true risk type is among the 5 neighbours for 93.4% of dev alerts, but the vote picks it for 81.3% (I-25 in `reports/INVESTIGATION.md`).
- The vote misses 310 of 1,658 dev alerts: **201 decision misses** (a true risk type was among the 5 neighbours but lost the vote) and **109 search misses** (none of the 5 neighbours has any true risk type). Files: `reports/s7_runs/vote_misses.csv`, `vote_confusion_matrix.csv`, `vote_neighbour_coverage.csv`.
- **Fire is a decision miss:** 148 dev alerts, Fire is among the neighbours for 80% but the vote picks it for 9% (it travels with other risk types and the more common label wins the vote). Search misses are Cuts (13 of 16), Asphyxiation, Microbiological, Health risk / other.
- **qwen form failures:** asked to copy an exact neighbour sentence, qwen2.5 glued sentences from two neighbours or paraphrased (dinosaur 12094 failed twice). It also invented details in free text, gave "yes" with no proof, and dropped risk types with "the description does not mention X". Fixed by pointing with ids and by code checks (below). Free-text invention is NOT fixed (known issue for the S9 reviewer, S6_NOTES.md 5.2).
- **Environment (LED chain 5713):** the true Environment is only 1 of 5 neighbours; both models list it second, after Chemical or Electric shock. Not solved.

## Current pipeline v2 (S7 Block 3)
Flow: ProductInput -> 5 library neighbours -> **router** -> vote route (no model) or LLM route (prompt B -> checks -> one retry) -> RiskAssessmentV2.
- **Router:** all 5 neighbours have the same set of risk types (non-empty, no "Other") -> the code fills the answer (decided_by "vote"). Any disagreement, even 4 against 1 -> LLM.
- **Prompt B:** the description comes as numbered pieces [D1], [D2] (cut at commas, " with ", " and ", sentence ends; noise such as "Product sold online ...", ASIN, identification number removed first, short word list in code). The neighbours' risk texts come as numbered sentences [774-2]. A checklist of every risk type in the neighbours ends the prompt.
- **The LLM only points, never copies:** `product_clues` = pairs {piece, risk_type}; per kept or dropped risk type it writes `neighbour_sentence_id`, match (yes/partly), short texts. The code fills neighbour_quote, candidate_piece_ids, candidate_quote, laws, evidence_type, status and decided_by.
- **Code checks and repairs (counted per alert):** unknown sentence id, sentence from a neighbour without that risk type, unknown piece id -> one retry with the exact error, then "failed". Repairs: `yes_downgraded` (yes with no clue pair becomes partly), `drop_undone` (a drop without a clue pair moves back as partly), `merges`, `clue_ignored` (pair whose risk type is not on the checklist), `skipped` (a risk type of the neighbours in neither list; counted, no retry). Kept risk types are sorted yes before partly: the first one is the scorecard's "one guess".
- **Where it lives:** `boxes/schemas_v2.py`, `boxes/analyst_v2.py`, `tools/check_v2.py` (6-alert check: `--run`, `--model qwen2.5:7b|qwen3:8b`), `tests/test_schemas_v2.py`, `tests/test_analyst_v2.py` (352 tests pass). Decisions in `S6_NOTES.md` sections 5 to 5.8 and `BUILD_LOG.md`. Predictions in `reports/block3_predictions.md`, run outputs in `reports/s7_runs/`. **These files are not committed yet (Dev types the git commands).**

## Runs 1-7 in 5 lines (same 6 check alerts: dinosaur 12094 + 5 library alerts; outputs in `reports/s7_runs/`)
1. Runs 1-2 (qwen2.5:7b copies quotes): one failed form (dinosaur), invented details, "yes" with no proof, empty laws, true Environment skipped on 5713.
2. Run 3 (sentence ids): no failed forms; qwen never filled the description quote.
3. Runs 4-5 (description pieces, then clue pairs): qwen now ties clues to risk types, a "yes" appears for the first risk type of every LLM alert.
4. Run 6 (noise removed): "Product sold online" no longer used as proof; weak proof moves to other trivial pieces ("orange."). The code cannot judge relevance.
5. Run 7 (qwen3:8b thinking off against qwen2.5:7b): both get the first risk type right on 5 of 6 (5713 wrong for both); qwen3 skips no risk type (qwen2.5 skips 3) but is about 4 times slower (about 48 s against 13 s per LLM alert).

## Rules
- **Tune only on the library slice, never on dev.** (Check runs used library alerts plus the dinosaur, dev 12094, as a smoke test only.)
- The 50 codebook alerts (`reports/codebook_sample_dev50.csv`) are excluded from scoring.
- **S7 pass test, unchanged:** the system wins only if the margin of error of (its macro-F1 minus the vote's macro-F1) on dev is entirely above 0. Otherwise it is a tie and we keep the vote.
- **Laws are a placeholder until S8:** the code copies them from the cited neighbours. Report law scores, do not tune for them.
- The test split stays closed until S14.

## Next step: Block 4
Run 100 **library** alerts through: the vote, qwen2.5:7b and qwen3:8b (same pipeline v2, thinking off for qwen3). Score with the fixed scorecard (risk type hit rate and macro-F1) and compare with the vote with margins of error. Free Gemini quota is tiny (`gemini-3.5-flash`: 20 requests per day), so Gemini waits until the local models are understood. No dev run until the settings are frozen.

## Future sessions
| Session | Topic |
|---|---|
| S7 | LLM + RAG scored against the vote (stability, memorisation leakage) |
| S8 | rulebook and citations (real laws) |
| S9 | guardrails and a reviewer (checks free text) |
| S10-S11 | agent and LangGraph |
| S12 | FastAPI and Streamlit |
| S13 | Docker and CI |
| S14 | open the test split once and write honest limits |

## How we work
Plain, everyday language. One small box at a time (name, in, out, example). Dev writes the spec (and, for check runs, a prediction) before anything runs. Plan Mode before edits. Dev types the git commands. Show run output as a table. After a local qwen run, `ollama stop <model>` so the tests get GPU memory.

---

## 1. The full original row (every column)

Dev alert 12094, the dinosaur.

| Column | Value | Goes into ProductInput? |
|---|---|---|
| index | 12094 | no |
| category | Toys | **yes** |
| product | Soft toy | **yes** |
| name | Dinosaurier | no |
| brand | STYRASSIC PARK | no |
| model_type | FG241019056 | no |
| description | Set consisting of a toy dinosaur with glued-on eyes and a charging cable. Size of toy dinosaur: 32 cm. | **yes** |
| country_of_origin | People's Republic of China | no |
| risk_types | ["Choking"] | **never** (answer) |
| risk_description | Small parts can easily detach (the eyes of the toy). As a consequence, a small child may put them in the mouth and choke on them. The product does not comply with the requirements of the Toy Safety Directive nor with the European standard EN 71-1. | **never** (answer) |
| law_names | ["Toy Safety Directive"] | **never** (answer) |
| standard_codes | ["EN 71-1"] | **never** (answer) |
| case_number | SR/02458/25 | no |
| alert_url | https://ec.europa.eu/safety-gate-alerts/screen/webReport/alertDetail/10094963 | no |
| report_date | 2025-07-04 | no |
| notifying_country | Austria | no |
| barcode, batch_number | null | no |
| group_id | SR/02458/25 | no |
| twin_group | 11829 | no |
| same_words_in_library | false | no |
| is_thin | false | no |

## 2. What ProductInput keeps from it

```python
ProductInput(
    category="Toys",
    product="Soft toy",
    description="Set consisting of a toy dinosaur with glued-on eyes and a charging cable. Size of toy dinosaur: 32 cm.",
)
```

Only 3 of the 22 columns pass through. The risk text above already says "choke", so if it reached Gemini, the answer would be given away. `ProductInput` has no options: its three fields are all required, and extra fields (like `risk_types`) are rejected.
