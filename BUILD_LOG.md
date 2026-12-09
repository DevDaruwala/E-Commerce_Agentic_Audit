# Build Log

Automatic progress log, appended to by a git post-commit hook on every
commit. One entry per commit: date/time, commit message, and a one-line
summary of files changed. Local to this machine only (.git/hooks/ isn't
tracked by git, so this file's *contents* accumulate here but the
mechanism generating them doesn't travel with clones).

## 2026-11-10 14:38:32

**Commit:** Remove the old audit project files

The project was reset. The old app, frontend, tests, docs and sample data are removed from the repo. They stay in the git history. Kept: data/fetch_rapex.py, the script that downloads the raw Safety Gate data.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 44 files changed, 15189 deletions(-)

---

## 2026-11-10 14:40:03

**Commit:** Add preprocessing pipeline, text functions and library embeddings

run_pipeline splits the alerts by date, removes duplicates and twins, flags thin descriptions and saves data/splits. embed_library and save_embeddings create the library embeddings for two text versions (build_embeddings.py). Tests included. Raw data is read-only. Splits and embeddings are ignored by git because one command rebuilds them.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 19 files changed, 2209 insertions(+)

---

## 2026-11-10 14:40:03

**Commit:** Add data report (Quarto) with 20 sections of findings

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 2 files changed, 701 insertions(+)

---

## 2026-11-11 00:48:55

**Commit:** Add embedding probes, probe report, investigation log and /addinvest

Probes (26) with tests, Quarto probe report and saved results, ChromaDB build, investigation log (I-01 to I-22) with the session plan, and the /addinvest command.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

**Files changed:** 82 files changed, 48735 insertions(+), 6 deletions(-)

---

## 2026-11-11 23:11:59

**Commit:** Move raw data to data/raw/, merge GPS law names into one label (I-15, I-16, I-21)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 7 files changed, 126 insertions(+), 31 deletions(-)

---

## 2026-11-11 23:12:13

**Commit:** Add scorecard (hit rate, macro-F1, four views) and the luck, category rule and vote baselines

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 6 files changed, 549 insertions(+)

---

## 2026-11-11 23:12:23

**Commit:** Add classifier: make_answers, train_classifier, classifier_guess (S4 blocks 1-3)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 2 files changed, 380 insertions(+)

---

## 2026-11-17 22:08:10

**Commit:** Add two-head network (S5) and compare_methods; classifier and network rows in the baseline table

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

**Files changed:** 10 files changed, 1121 insertions(+), 17 deletions(-)

---

## 2026-11-17 22:08:10

**Commit:** Add network improvement runs: undersampling, text fields, screening, oversampling winner

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

**Files changed:** 19 files changed, 1421 insertions(+)

---

## 2026-11-17 22:08:10

**Commit:** Add bge fine-tuning (LP-FT) and its dev results

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

**Files changed:** 6 files changed, 809 insertions(+)

---

## 2026-11-17 22:08:10

**Commit:** Close the model chapter: findings I-23 to I-25, frozen scoreboard, learning log

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

**Files changed:** 6 files changed, 490 insertions(+)

---

## 2026-12-08 09:44:39

**Commit:** Add low-information flag for thin descriptions (content_word_count) and box command update

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 3 files changed, 114 insertions(+), 17 deletions(-)

---

## 2026-12-08 09:44:39

**Commit:** S6: ProductInput and RiskAssessment forms, codebook v1, analyst pipeline, qwen and Gemini runs on dev

- boxes/schemas.py: ProductInput; DangerClaim and RiskAssessment (allowed risk types read from the codebook, laws from the library)
- knowledge/codebook_v1.yaml (self-tested on 10 library alerts) and law_names.yaml
- boxes/analyst.py: neighbours, promptbook, checks, LangGraph pipeline
- tools: reading-pass editor, run_analyst (resumable), score_runs, make_law_list
- reports: qwen2.5:7b full dev run (1,608 alerts), Gemini flash-lite partial run, comparison with the vote, qwen confusion matrix

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 27 files changed, 4839 insertions(+)

---


## 2026-12-08 (decision, not a commit): S7 Block 3

- RiskAssessment v2 = `LLMAnswer` (what the LLM fills) + final form (status, decided_by, evidence_type filled by the code). v1 stays.
- Router: all 5 neighbours with the same risk types -> vote route, no LLM call; any disagreement (even 4 vs 1) -> LLM. Empty or "Other" agreed sets go to the LLM.
- Prompt B: quote the neighbour's cause, copy the candidate's clue words, keep (yes/partly) or drop.
- Drop rule: drop only when the description shows the cause cannot apply; "not mentioned" = keep as "partly".
- Code checks: bad neighbour quote or unknown id -> one retry with the exact error; fake candidate quote -> emptied; duplicates -> merged; all repairs counted per alert.
- Approved with 5 changes: looser quote matching (case, edge punctuation), kept dangers sorted yes before partly, danger must be a risk type of a cited neighbour (else retry), `skipped` counted and logged (no retry), check run removes twin_group members.
- Tests: 251 before, 293 after the first build, more after the five changes (all pass). Details in S6_NOTES.md section 5.

---

## 2026-12-08 (decision, not a commit): S7 Block 3, round 2

- Quotes danger by danger: ONE exact sentence from ONE neighbour that has the danger; the retry message names exactly what failed (mixed neighbours).
- No proof, no "yes": yes with an empty candidate_quote becomes partly (`yes_downgraded`).
- `laws` removed from the LLM form; the code fills it from the cited neighbours' law_names (placeholder until S8).
- Checklist of the neighbours' risk types added to the user prompt; `skipped` still counted.
- Prompt rule against invented details; "free-text invention" recorded as a known issue for the S9 reviewer.
- Tests: 322 pass. Re-run of the same 6 alerts: see S6_NOTES.md section 5.3.

---

## 2026-12-08 (decision, not a commit): S7 Block 3, round 3

- Drop needs proof: a dropped risk type without real description words in its candidate_quote is moved back to dangers as "partly" (`drop_undone`).
- Sentence ids: prompt numbers every neighbour sentence like [774-2]; the LLM writes only the id (`neighbour_sentence_id`); the code fills `neighbour_quote`. Bad id or wrong neighbour -> one retry.
- Tests: 330 pass. Run 3 results in S6_NOTES.md section 5.4.

---

## 2026-12-08 (decision, not a commit): S7 Block 3, round 4

- Description cut into numbered pieces [D1].. ; LLMAnswer starts with `product_clues`; candidate_quote replaced by `candidate_piece_ids` (the code fills the exact words). Unknown piece id -> one retry.
- `fake_quote_emptied` and `quote_in` removed (the LLM no longer writes quotes). Tests: 337 pass. Results in S6_NOTES.md section 5.5.

---

## 2026-12-08 (decision, not a commit): S7 Block 3, round 5

- `product_clues` = list of {piece, risk_type} pairs; the code fills candidate_piece_ids / candidate_quote per danger and the proof of dropped items from them. Pair with a risk type not in the checklist is ignored (`clue_ignored`). Unknown piece id -> one retry.
- Tests: 344 pass. Results in S6_NOTES.md section 5.6.

---

## 2026-12-08 (decision, not a commit): S7 Block 3, round 6

- Noise (the "Product sold online ..." sentence, ASINs, identification number / unique identifier) removed in `split_pieces` before numbering, from a short word list in code. Tests: 352 pass. Results in S6_NOTES.md section 5.7.

---

## 2026-12-08 (decision, not a commit): S7 Block 3, run 7

- Same 6 alerts with qwen3:8b (thinking off) against qwen2.5:7b: `make_qwen_v2(model, thinking)` and `check_v2.py --model`; no other code change. Results in S6_NOTES.md section 5.8.

---

## 2026-12-08 22:42:22

**Commit:** S7 Blocks 3-4: pipeline v2, router, prompt B, Block 4 library runs, weighted vote, dev-run tools

Pipeline v2 (schemas_v2, analyst_v2) with vote/LLM router, code-filled forms and checks.
Block 4: vote vs qwen2.5:7b vs qwen3:8b on 100 library alerts, Gemini partial run,
weighted vote on a 2,000-alert library slice, and the overnight S7 dev run tools.
Run outputs of the dev run still in progress are not included.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>

**Files changed:** 41 files changed, 7509 insertions(+), 25 deletions(-)

---


## 2026-12-09

S7 dev run scored: reports/S7_dev.md. Search misses (does looking wider help?, library slice, CPU): reports/S7_search_misses.md.

---
