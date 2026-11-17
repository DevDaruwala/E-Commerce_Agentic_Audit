# Knowledge transfer: Product Risk Analyst

*Status on 2026-11-10. Written for anyone taking over this project (a new teammate or a new Claude session). It states what exists, what was decided and why, and what comes next. If it disagrees with `claude.md`, `claude.md` wins.*

## 0. Where we left off (2026-11-17)

Sections 2, 3, 8 and 9 below are from 2026-11-10 and partly out of date. This section wins.

- **The model chapter is closed.** Built and scored on dev, with margins of error:
  - S2: scorecard (`boxes/scorecard.py`)
  - S3: luck, category rule and vote baselines (`boxes/baseline.py`)
  - S4: logistic regression (`boxes/classifier.py`)
  - S5: two-head PyTorch network (`boxes/network.py`)
  - improvement screening and oversampling (`boxes/improve_network.py`, `boxes/improve_final.py`,
    `boxes/combine.py`)
  - encoder fine-tuning (`boxes/finetune.py`)
  - 207 tests pass.
- **Frozen baselines:** the vote and network A, in `reports/SCOREBOARD.md`.
  - Network A beats the vote only on law hit rate.
  - Danger is a tie for every method (I-23, I-24).
- **Key finding for what comes next (I-25):** a true danger is among the 5 neighbours for 93% of dev
  alerts, but the vote picks it for 81%. The fix needs the neighbours' risk texts, so this is
  Gemini's job.
- **Next session: S6.** First the GenAI basics primer, then the thin pipeline:
  - `ProductInput` and `RiskAssessment` schemas
  - real neighbours, with placeholder Gemini, placeholder rulebook and placeholder checks
  - one real Gemini call returning a valid schema
- **Session plan S0 to S14:** the Risk Analyst Roadmap page. Concepts are logged in `LEARNING_LOG.md`.
- **Fine-tuned embeddings** sit in `data/experiments/` (git-ignored, about 80 MB).

## 1. The aim

**Given a product description, predict how the product could hurt someone, explain why, and back it up with EU safety rules and similar past cases. Score it against real EU Safety Gate (RAPEX) inspector reports.**

It is a **risk analyst**, not a safe/unsafe detector: every Safety Gate item is unsafe, so the output means "worth a human look", never "this product is safe". Full design: `project_plan.md`. How we work together: `claude.md` and `DEV_RULES.md`.

The owner (Dev) is a data-science master's student and a beginner coder. The goal is a project he can explain and defend in interviews, so every step is explained in plain language, one small box at a time.

## 2. Where we are (one paragraph)

Phase 1 ("find the danger" with similar past alerts) is built up to the choice of an embedding. The data is cleaned and split by date, the library is embedded in four ways and stored in ChromaDB, and 26 probes on the dev set show that **similar-alert search works well: about 79 of 100 neighbour sets share a danger with the new alert, 2.6 times better than luck.** Not built yet: the vote and weak-match warning as real system parts, the Gemini steps (Phase 2), the rulebook, the API and the web page.

## 3. What exists

| Part | State | Where |
|---|---|---|
| Data pipeline (pool, split by date, dedupe, twins, flags) | Done, tested | `boxes/preprocessing.py`, `python -m boxes.preprocessing` |
| Text for one alert (`make_text` and variants) | Done | `boxes/preprocessing.py`, `boxes/similar_alerts.py` |
| Embedding (`load_model`, `embed_texts`, `embed_library`, `save_embeddings`) | Done | `boxes/similar_alerts.py` |
| Four embeddings, saved as files and in ChromaDB | Done | `data/embeddings/`, `data/chroma/` |
| Probe foundation (boxes 1 to 8) | Done; Dev still writes the tests for boxes 6, 7, 8 | `boxes/probes.py` |
| 26 probes, runner, report | Done | `boxes/probe_groups.py`, `boxes/run_probes.py`, `reports/probe.qmd` |
| Data report (first look at the data) | Done, partly stale (see 8) | `data_report.qmd` |
| Neighbours vote, weak-match warning, classifier baseline | Measured in the probes, not yet a system part | |
| Gemini analyst, rulebook, guardrails, FastAPI, Streamlit | Not started (the old app was removed) | |

120 tests pass (`python -m pytest tests -q`).

## 4. The data

- Source: EU Safety Gate alerts. Raw files `data/knowledge.jsonl`, `dev.jsonl`, `test.jsonl` hold 17,275 alerts together (unique case numbers). They are **read-only and never changed**. `data/fetch_rapex.py` downloads the data again. See `data/README.md`.
- The old split was not by date and had twins across parts, so `run_pipeline` pools the files and splits again: library = oldest 70%, dev = next 10%, test = newest 20%. A group of twins (same product, name, brand, description) stays whole, in the part of its oldest alert.
- After removing duplicates (same product and same answer; the oldest is kept) in `data/splits/`:

| Part | Alerts | Used for |
|---|---|---|
| library | 11,913 | what the search looks in |
| dev | 1,658 | trying things and the probes |
| test | 3,370 | final score, run once. **Never opened by any probe.** |

- Flags on each alert: `is_thin` (description only repeats the product), `same_words_in_library` (dev/test: product + description match a library alert), `twin_group`, and a new `index` (position in date order). **`index` is the key that ties a card across files; the row position is not** (removed duplicates leave gaps).
- Fields kept: category, product, name, brand, description, country, risk types, risk description, laws, dates and more. Risk type, risk description and law are **answers**: they are never part of a query.

## 5. The four embeddings (the "collections")

| # | Name | Text that was embedded for each library alert | Model |
|---|---|---|---|
| 1 | `category_product_and_description__all-mpnet-base-v2` | category + product + description | mpnet |
| 2 | `category_product_description_and_risk__all-mpnet-base-v2` | the same + the risk text | mpnet |
| 3 | `category_product_and_description__bge-base-en-v1.5` | category + product + description | bge |
| 4 | `category_product_description_and_risk__bge-base-en-v1.5` | the same + the risk text | bge |

All have 11,913 rows of 768 numbers, every row scaled to length 1 (cosine = a plain multiplication), no query prefix for bge. Collections 2 and 4 have the answer inside the library text, so a new question **must never contain risk text** (the probes confirm this inflates the score from about 0.73 to 0.91). The saved files are `.npy` plus a `_cards.json` (the card number of each row); ChromaDB holds the same numbers with labels (index, row, category, product, risk types, laws, is_thin, twin_group, date).

## 6. What the probes found (dev set, 1,658 alerts, k = 5)

Full report: `reports/probe.html` or `reports/probe.pdf`. Raw numbers: `reports/probe_results/*.csv`. Run log: `reports/RUN_LOG.md`.

- **Best collection: bge plain** (precision@5 0.79, lift 2.6 over a chance level of 0.30, vote accuracy 0.81, macro-F1 0.43). mpnet plain is almost as good (0.78; the difference may be luck). The simple rule "most common danger of the category" gets 0.70 vote accuracy and 0.24 macro-F1.
- **Near-copies:** in the plain collections about 37 of 100 dev alerts have a near-copy (similarity 0.95 or more) in the library; without them the mpnet plain score drops from 0.78 to 0.71. Report scores with and without them.
- **Weak-match cut-off:** below a best-match similarity of about 0.88 treat the answer as low confidence.
- **No weak danger type** among types with 30 or more alerts; the lowest in absolute terms are Fire (0.44 against luck 0.09) and Environment.
- **Does not help:** removing hint words, adding product names, centring the vectors, ten neighbours instead of five, a category filter instead of category in the text.
- **Surprise:** neighbours come from the same country far more than luck (37 in 100 against 9), so country writing style pulls matches together. bge fingerprints also lean more (random pairs average 0.54, mpnet 0.32).
- **B9 (chemical names)** was skipped on purpose: it waits for Dev to read and approve a substance list.

## 7. Rules that must not be broken

1. **Never open or score the test split** until the final run. Probes read only `library` and `dev` (a guard in `boxes/probes.py`; a test checks the source never names the test file).
2. **Never change** the raw data, the splits, the saved embeddings or `data/chroma/`.
3. **Dev queries never contain risk text.** Embed a query with the same model as the collection it searches.
4. Match vectors to alerts **by card number (`index`)**, never by row order.
5. Fixed seed 0; every probe number goes to a CSV; never invent a result ("not available" plus the reason).
6. **Dev types all git commands himself.** Show the diff and a commit message first. Use Plan Mode before editing files. One box at a time, comment every step, ask 2 short questions after code. Dev writes the tests for core AI pieces (still open: `top_k_neighbours`, `precision_at_k`, `chance_precision`).
7. Plain language, explain every technical word the first time.

## 8. Open items and known problems

- **Dev's tests for boxes 6, 7, 8 are not written yet.**
- **Nothing since commit `59df980` is committed.** Waiting in git: the ChromaDB code and tests, the second model changes, all of `boxes/probe*.py`, `boxes/run_probes.py`, the new tests and `reports/`. The commit commands are in the last session's summary. Last commit pushed to GitHub: `59df980`.
- `data_report.qmd` still analyses the old `knowledge.jsonl`; its sections 2, 4 and 5 (shape, duplicates, missing values) are out of date. It should be pointed at `data/splits/library.jsonl`.
- Undecided: how `name + description` text should treat a missing name (12.6% of names are missing); the third text version (product + description only) exists as `make_text` but has no embedded collection.
- B9 waits for the substance list. The second model's tokenizer was only checked through mpnet's token counts (the longest text is 334 tokens against limits of 384 and 512).
- ChromaDB's search is **approximate**: its neighbours equal the plain NumPy search for only about two thirds of alerts, though scores agree to 0.002. The plain search is the reference.
- Dev covers almost one year (2025), so effects of time cannot be judged.
- Still to collect: 30 to 50 real seller listings, picked from the test split, for the final check.

## 9. Next steps (in the plan's order)

1. Dev writes his tests; commit.
2. Decide the collection (bge plain unless Dev decides otherwise) and make the **neighbours vote** and the **weak-match warning** real parts. Add the classifier baseline from `project_plan.md` section 9.
3. Run the final score on the test split **once**, only after the choices above are frozen.
4. Phase 2: Gemini analyst with the 5 neighbours (structured output), the rulebook (GPSR and standards), guardrails, then FastAPI and Streamlit. Real-listing set and the hint-removed / marketing-style stress tests come after.

## 10. How to run things

Use the conda env `AI` (`/home/dev/anaconda3/envs/AI/bin/python`). Run from the project folder.

| Task | Command |
|---|---|
| Rebuild the clean splits from the raw files | `python -m boxes.preprocessing` |
| Rebuild the embeddings (add `BAAI/bge-base-en-v1.5` for bge) | `python -m boxes.build_embeddings` |
| Rebuild the ChromaDB collections | `python -m boxes.build_chroma` |
| Re-run all probes and render the report (about 4 minutes) | `python -m boxes.run_probes` |
| Only re-render the report from saved CSVs | `tools/quarto.sh render reports/probe.qmd --no-execute-daemon` |
| Tests | `python -m pytest tests -q` |
| Demo: new product text to neighbours | `python -m boxes.demo_search` |

Gotchas: always render with `--no-execute-daemon` (Quarto otherwise reuses an old Python kernel); `tools/quarto.sh` runs Quarto without `conda activate`; `data/chroma/`, `data/splits/`, `data/embeddings/` and the probe cache are git-ignored because one command rebuilds each; run `run_probes` with `TMPDIR` set to a scratch folder (it copies Chroma for the load check).

## 11. Where things are

```
boxes/preprocessing.py   cleaning, split, twins, duplicates, flags, run_pipeline
boxes/similar_alerts.py  text recipes, load_model, embed_texts, embed_library, save/load, ChromaDB
boxes/probes.py          probe foundation (boxes 1 to 8), statistics, writers, ProbeContext
boxes/probe_groups.py    the 26 probes     boxes/run_probes.py  the runner
boxes/probe_charts.py, probe_report.py     chart helpers and the report text (read CSVs only)
boxes/data_analysis.py   analysis behind data_report.qmd
reports/                 probe.qmd, probe.html, probe.pdf, RUN_LOG.md, probe_results/
data/                    raw files (read-only), splits/, embeddings/, chroma/, README.md
tests/                   120 tests          tools/quarto.sh   Quarto wrapper
project_plan.md  claude.md  DEV_RULES.md   the plan, the working rules, Dev's rules
```
