# S7 Block 4: vote, qwen2.5:7b and qwen3:8b on 100 library alerts

Library only (no dev, no test). **9 alerts** scored (seed 0, the alert and its twin group removed from its 5 neighbours; the same neighbours for all systems). One guess = first listed risk type; multi = every kept risk type. A failed form counts as a miss. Margins: 95% bootstrap, 1,000 resamples. Systems scored: vote, qwen2.5:7b, gemini.

## 1. Hit and macro-F1 (one guess)

| System | First-guess hit [95%] | Risk-type macro-F1 [95%] |
|---|---|---|
| vote | 0.778 [0.444, 1.000] | 0.611 [0.333, 0.800] |
| qwen2.5:7b | 0.667 [0.333, 0.892] | 0.476 [0.250, 0.843] |
| gemini | 0.667 [0.333, 0.892] | 0.532 [0.250, 0.843] |

## 2. Multi view (all kept risk types; easier to hit, read as extra)

| System | Hit [95%] | Macro-F1 [95%] |
|---|---|---|
| qwen2.5:7b | 0.778 [0.444, 1.000] | 0.504 [0.360, 0.850] |
| gemini | 0.889 [0.667, 1.000] | 0.632 [0.498, 0.836] |

## 3. Model minus vote (one guess, paired)

| System | Hit diff | Verdict | Macro-F1 diff | Verdict |
|---|---|---|---|---|
| qwen2.5:7b | -0.111 [-0.333, +0.000] | tie | -0.135 [-0.300, +0.167] | tie |
| gemini | -0.111 [-0.333, +0.000] | tie | -0.079 [-0.250, +0.192] | tie |

Library slice, so no S7 pass/fail verdict: this only says which model deserves the dev run.

## 4. Fire and Environment recall

| Risk type | Alerts with it | View | vote | qwen2.5:7b | gemini |
|---|---|---|---|---|---|
| Fire | 2 | one guess | 0.000 | 0.500 | 0.500 |
| Fire | 2 | multi | 0.000 | 1.000 | 1.000 |
| Environment | 1 | one guess | 1.000 | 0.000 | 0.000 |
| Environment | 1 | multi | 1.000 | 1.000 | 1.000 |

Very few alerts per type: hints only.

## 5. Failures, repairs, route and time

| System | Failed forms | Retries | yes_downgraded | drop_undone | merges | clue_ignored | skipped risk types | On the vote route | Seconds per alert (all) | Seconds per LLM-route alert |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | 0 (0%) | 0 | 6 | 7 | 0 | 0 | 8 | 0 of 9 | 11.0 | 11.0 |
| gemini | 0 (0%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 of 9 | 7.7 | 7.7 |

Repair counts are summed over the alerts. The vote route gives the same answer in both models (the code fills it).

## 6. Every alert where Gemini's first guess differs from the vote (2 of 9)

| Alert | Product | True risk types | Vote | qwen2.5 | Gemini | Who was right |
|---|---|---|---|---|---|---|
| 6318 | Toys \| Electric toy | Environment | Environment | Choking | Chemical | vote |
| 8636 | Motor vehicles \| Passenger car | Fire, Injuries | Injuries | Fire | Fire | both |

Gemini wins 0, vote wins 1, both right 1, neither 0.
