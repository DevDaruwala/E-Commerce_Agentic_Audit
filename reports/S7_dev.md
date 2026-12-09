# S7 dev: vote, vote-rank, qwen2.5:7b and qwen3:8b

Dev alerts only (the 50 codebook alerts left out, test never opened). Pipeline v2 unchanged. One guess = first listed risk type; multi = every kept risk type. A failed form counts as a miss. Margins: 95% bootstrap (1,000 resamples, seed 0). Neighbours: the same 5 library neighbours for every system.

Alerts finished per system: vote 1608 of 1608, voterank 1608 of 1608, qwen2.5:7b 1608 of 1608, qwen3:8b 1608 of 1608.

## 1. Main table (1608 alerts finished by every system)

| System | First-guess hit [95%] | Risk-type macro-F1 [95%] |
|---|---|---|
| vote | 0.813 [0.795, 0.833] | 0.433 [0.385, 0.473] |
| voterank | 0.804 [0.785, 0.823] | 0.437 [0.385, 0.477] |
| qwen2.5:7b | 0.799 [0.780, 0.819] | 0.468 [0.416, 0.511] |
| qwen3:8b | 0.800 [0.780, 0.820] | 0.467 [0.411, 0.512] |

Multi view (everything the LLM kept; easier to hit, read as extra):

| System | Multi hit [95%] | Multi macro-F1 [95%] |
|---|---|---|
| qwen2.5:7b | 0.859 [0.843, 0.877] | 0.436 [0.392, 0.472] |
| qwen3:8b | 0.919 [0.905, 0.932] | 0.427 [0.388, 0.460] |

## 2. S7 pass test (risk-type macro-F1, view All, one guess)

Against the frozen vote this is the S7 rule: PASS only if the whole interval is above 0, otherwise TIE and the vote stays. The vote-rank column is extra information, not part of the rule.

| System | minus vote | Verdict (S7) | minus vote-rank | Verdict |
|---|---|---|---|---|
| qwen2.5:7b | +0.035 [+0.002, +0.065] | PASS | +0.031 [-0.002, +0.064] | TIE |
| qwen3:8b | +0.035 [+0.002, +0.064] | PASS | +0.031 [-0.001, +0.059] | TIE |
| qwen2.5:7b gated | +0.029 [+0.001, +0.055] | PASS | +0.025 [-0.010, +0.059] | TIE |
| qwen3:8b gated | +0.037 [+0.006, +0.064] | PASS | +0.033 [+0.004, +0.061] | PASS |

For reference, vote-rank minus vote: +0.004 [-0.027, +0.032] (TIE). Gated = the LLM may change the vote's first guess only when its first risk type has match yes with product pieces.

## 3. Split by route

| Route | Alerts | System | First-guess hit | Macro-F1 |
|---|---|---|---|---|
| vote | 839 | vote | 0.954 | 0.494 |
| vote | 839 | voterank | 0.954 | 0.494 |
| vote | 839 | qwen2.5:7b | 0.954 | 0.494 |
| vote | 839 | qwen3:8b | 0.954 | 0.494 |
| vote | 839 | qwen2.5:7b gated | 0.954 | 0.494 |
| vote | 839 | qwen3:8b gated | 0.954 | 0.494 |
| llm | 769 | vote | 0.661 | 0.354 |
| llm | 769 | voterank | 0.641 | 0.366 |
| llm | 769 | qwen2.5:7b | 0.629 | 0.398 |
| llm | 769 | qwen3:8b | 0.632 | 0.393 |
| llm | 769 | qwen2.5:7b gated | 0.658 | 0.392 |
| llm | 769 | qwen3:8b gated | 0.654 | 0.397 |

Vote route = all 5 neighbours have the same risk types (the code fills the answer, no model). On that route the LLM systems equal the vote.

## 4. Failures, retries, repairs, skipped, time (each model on all alerts it finished)

| System | Alerts | Failed forms | Retries | yes_downgraded | drop_undone | merges | clue_ignored | Skipped risk types | LLM-route alerts | Seconds per alert (all) | Seconds per LLM-route alert |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:7b | 1608 | 45 (2.8%) | 65 | 320 | 453 | 1 | 3 | 638 | 769 | 5.0 | 10.4 |
| qwen3:8b | 1608 | 10 (0.6%) | 21 | 41 | 561 | 0 | 9 | 97 | 769 | 13.8 | 28.8 |


## 5. Fire and Environment recall (first guess is the risk type; of the alerts that truly have it)

| Risk type | Alerts with it | vote | voterank | qwen2.5:7b | qwen3:8b | qwen2.5:7b gated | qwen3:8b gated |
|---|---|---|---|---|---|---|---|
| Fire | 140 | 0.086 | 0.107 | 0.100 | 0.229 | 0.071 | 0.157 |
| Environment | 111 | 0.595 | 0.559 | 0.459 | 0.441 | 0.505 | 0.450 |


## 6. Limits

- Dev is scored once for this version. Nothing here may be used to tune prompt B; any change is a new decision.
- Laws are a placeholder until S8 and are not scored here. Free-text invention is not checked by code (S9).
- The gated variant is scored from the saved answers; it was defined before the run, not chosen from the results.
