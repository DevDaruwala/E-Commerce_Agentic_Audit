# Scoreboard

One row per system, all scored the same way: `scorecard` in `boxes/scorecard.py`, on dev (1,658
alerts), one guess per alert. "Better" or "worse" only counts when the 95% interval of the
difference (paired bootstrap, `compare_methods` in `boxes/baseline.py`) does not cross zero.

## Frozen Phase 1 baselines (2026-11-17)

No more tuning on these. Every new system (Gemini alone, Gemini + RAG, the Investigator agent) is
compared against both rows, with margins of error.

| System | View | Danger hit | Danger macro-F1 | Law hit | Law macro-F1 | Source |
|---|---|---|---|---|---|---|
| **Vote (5 neighbours)**, the baseline | All | 0.8130 | 0.4283 | 0.8987 | 0.6451 | `reports/baseline_table.csv` |
| | Without copies | 0.7890 | 0.4297 | 0.8705 | 0.6352 | |
| | Without Chemical | 0.6852 | 0.4130 | 0.8646 | 0.5615 | |
| | Without both | 0.6934 | 0.4186 | 0.8494 | 0.5583 | |
| **Network A** (oversampling 0.5, seed 0) | All | 0.8022 | 0.4519 | **0.9198** | 0.6449 | `reports/improve_final_dev_scores.csv` |
| | Without copies | 0.7730 | 0.4505 | **0.8985** | 0.6392 | |
| | Without Chemical | 0.6782 | 0.4439 | **0.9028** | 0.5831 | |
| | Without both | 0.6825 | 0.4469 | **0.8942** | 0.5834 | |

**Bold** = better than the vote with margins. Everything else is a tie with the vote.

## Other systems already scored (for reference, not baselines)

| System | Danger hit | Danger macro-F1 | Law hit | Law macro-F1 | Source |
|---|---|---|---|---|---|
| Luck (most common value) | 0.4789 | 0.0381 | 0.2986 | 0.0192 | `reports/baseline_table.csv` |
| Category rule | 0.6972 | 0.2369 | 0.8311 | 0.4271 | `reports/baseline_table.csv` |
| Classifier balanced | 0.7823 | 0.4643 | 0.9041 | 0.6217 | `reports/baseline_table.csv` |
| Network plain (S5) | 0.8088 | 0.4278 | 0.9107 | 0.4972 | `reports/baseline_table.csv` |
| Fine-tuned plain (seed 0) | 0.8172 | 0.4236 | 0.9047 | 0.5346 | `reports/finetune_scores.csv` |

All rows above: "All" view.

## What a new system has to show

- The four views above, through the same `scorecard`.
- `compare_methods` against the vote and against network A.
- Dev scored once per finished version. Prompts and settings are chosen on the library's
  validation part.
- Where the room is (I-25): a true danger is among the 5 neighbours for 0.934 of dev alerts, but
  the vote picks it for 0.813.
