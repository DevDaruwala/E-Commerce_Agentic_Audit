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

