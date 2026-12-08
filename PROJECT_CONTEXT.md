# Project context: product risk analyst

Status on 2026-12-07, during session S6. Owner: Dev, a data-science master's student and beginner coder.

## Aim
Given a product description (category, product, description), predict how the product could hurt someone, explain why, and back it up with EU safety laws and similar past cases. It is a risk analyst ("worth a human look"), not a safe/unsafe detector. It is scored against real inspector reports.

## Dataset
EU Safety Gate (RAPEX) alerts: about 17,000 unsafe-product reports. Each has category, product, name, brand, description, country, risk types (18 kinds, e.g. Chemical, Injuries, Choking, Fire), a risk description, and laws. The risk types and laws are the answer key and are never part of an input.

Split by date, with twins kept together:

| Part | Alerts | Used for |
|---|---|---|
| library | 11,913 (oldest 70%) | what the search looks in |
| dev | 1,658 | trying things |
| test | 3,370 (newest) | opened once, at the end |

Chemical is about half of all labels. 11% of alerts have more than one danger.

## Done so far (S0-S5, the model chapter)
- Data cleaned, deduplicated and split by date. Embeddings (mpnet, bge) stored in ChromaDB.
- Finding the 5 most similar past alerts works well.
- Fixed scorecard (hit rate, macro-F1, margins of error by bootstrap).
- Baselines: luck, category rule, neighbour vote, logistic regression, a two-head PyTorch network, bge fine-tuning. The vote and the network are the frozen baselines.
- Key result: the network beats the vote only on law hit rate. Danger is a tie.
- Key finding: a true danger is among the 5 neighbours for 93% of dev alerts, but the vote picks it for 81%. Reading the neighbours' risk texts should close the gap, which is Gemini's job.

## Current session: S6 (thin pipeline, first Gemini use)
Plan: GenAI primer, then a pipeline that runs end to end: ProductInput -> 5 neighbours -> analyst -> checks -> RiskAssessment. Most parts are placeholders and ONE real Gemini call returns a valid schema. No scoring of Gemini yet.

- **Done:** ProductInput (Pydantic form, 3 required fields, extra fields rejected, 6 tests, 213 tests pass).
- **Now:** the codebook (definitions of each danger, edge cases, what counts or doesn't). The data holds only the danger names, with no official definitions, so we write them from the inspectors' risk texts. Dev is reading a 50-alert dev sample (`reports/codebook_sample_dev50.csv`) to write the edge cases.
- **Next:** RiskAssessment form (dangers limited to the codebook list), get_neighbours, placeholder analyst, promptbook, one real Gemini call (gemini-2.5-flash, key in `.env`), run_pipeline_one.
- **Pass test for S7**, written before any Gemini score: Gemini wins only if the margin of error of (Gemini macro-F1 minus vote macro-F1) on dev is entirely above 0. Otherwise it is a tie, and we keep the vote.
- **Rule:** few-shot examples come from the library, not from the 50 dev alerts. Those are excluded from S7 scoring.

## Future sessions
| Session | Topic |
|---|---|
| S7 | Gemini RAG scored against the vote (stability, memorisation leakage) |
| S8 | rulebook and citations |
| S9 | guardrails and a reviewer |
| S10-S11 | agent and LangGraph |
| S12 | FastAPI and Streamlit |
| S13 | Docker and CI |
| S14 | open the test split once and write honest limits |

## How we work
Plain, everyday language. One small box at a time (name, in, out, example). Dev writes the spec and a prediction before anything runs. Plan Mode before edits. Dev types the git commands.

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
