# S7 Block 4: vote, qwen2.5:7b and qwen3:8b on 100 library alerts

Library only (no dev, no test). **100 alerts** scored (seed 0, the alert and its twin group removed from its 5 neighbours; the same neighbours for all systems). One guess = first listed risk type; multi = every kept risk type. A failed form counts as a miss. Margins: 95% bootstrap, 1,000 resamples. Systems scored: vote, qwen2.5:7b, qwen3:8b.

## 1. Hit and macro-F1 (one guess)

| System | First-guess hit [95%] | Risk-type macro-F1 [95%] |
|---|---|---|
| vote | 0.920 [0.860, 0.970] | 0.631 [0.536, 0.780] |
| qwen2.5:7b | 0.910 [0.850, 0.960] | 0.630 [0.522, 0.801] |
| qwen3:8b | 0.870 [0.800, 0.930] | 0.598 [0.474, 0.781] |

## 2. Multi view (all kept risk types; easier to hit, read as extra)

| System | Hit [95%] | Macro-F1 [95%] |
|---|---|---|
| qwen2.5:7b | 0.930 [0.880, 0.970] | 0.634 [0.531, 0.785] |
| qwen3:8b | 0.950 [0.910, 0.990] | 0.615 [0.572, 0.758] |

## 3. Model minus vote (one guess, paired)

| System | Hit diff | Verdict | Macro-F1 diff | Verdict |
|---|---|---|---|---|
| qwen2.5:7b | -0.010 [-0.030, +0.000] | tie | -0.001 [-0.054, +0.062] | tie |
| qwen3:8b | -0.050 [-0.100, -0.010] | worse | -0.032 [-0.137, +0.065] | tie |

Library slice, so no S7 pass/fail verdict: this only says which model deserves the dev run.

## 4. Fire and Environment recall

| Risk type | Alerts with it | View | vote | qwen2.5:7b | qwen3:8b |
|---|---|---|---|---|---|
| Fire | 4 | one guess | 0.250 | 0.500 | 0.250 |
| Fire | 4 | multi | 0.250 | 0.750 | 0.750 |
| Environment | 6 | one guess | 0.833 | 0.667 | 0.500 |
| Environment | 6 | multi | 0.833 | 0.833 | 0.833 |

Very few alerts per type: hints only.

## 5. Failures, repairs, route and time

| System | Failed forms | Retries | yes_downgraded | drop_undone | merges | clue_ignored | skipped risk types | On the vote route | Seconds per alert (all) | Seconds per LLM-route alert |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | 0 (0%) | 0 | 19 | 19 | 0 | 0 | 35 | 58 of 100 | 3.7 | 8.9 |
| qwen3:8b | 0 (0%) | 3 | 5 | 24 | 0 | 0 | 3 | 58 of 100 | 12.3 | 29.3 |

Repair counts are summed over the alerts. The vote route gives the same answer in both models (the code fills it).
