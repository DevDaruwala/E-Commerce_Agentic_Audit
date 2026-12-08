# S7: weighted vote on a library slice

CPU only, no model. **2000 random library alerts** (seed 0); neighbours come from the rest of the library, with the alert itself and its twin group removed (0 alerts skipped for having fewer than 5 neighbours left). Dev and test were not read. One guess per alert (the risk type with the largest total weight). Ties go to the closest neighbour that has one of the tied risk types (the vote's rule), so only the weights differ. Margins are 95% intervals (1,000 resamples, seed 0).

## 1. First-guess hit and risk-type macro-F1

| Method | Hit [95% interval] | Macro-F1 [95% interval] |
|---|---|---|
| Normal vote (all equal) | 0.884 [0.871, 0.898] | 0.532 [0.500, 0.585] |
| By rank (1, 1/2, 1/3, 1/4, 1/5) | 0.883 [0.869, 0.896] | 0.589 [0.534, 0.639] |
| By similarity score | 0.883 [0.870, 0.897] | 0.534 [0.501, 0.586] |
| Closest neighbour only | 0.861 [0.847, 0.875] | 0.584 [0.527, 0.640] |

## 2. Difference to the normal vote (paired, same alerts)

Better or worse only when the interval does not cross 0.

| Method | Hit difference | Verdict | Macro-F1 difference | Verdict |
|---|---|---|---|---|
| By rank (1, 1/2, 1/3, 1/4, 1/5) | -0.001 [-0.009, +0.006] | tie | +0.057 [+0.003, +0.085] | better |
| By similarity score | -0.001 [-0.004, +0.002] | tie | +0.002 [-0.001, +0.005] | tie |
| Closest neighbour only | -0.023 [-0.035, -0.012] | worse | +0.052 [-0.008, +0.090] | tie |

Guesses that differ from the normal vote: rank 89, similarity 9, closest 243 of 2000.

## 3. Recall (of the alerts that truly have the risk type, the share where the first guess is it)

| Risk type | Alerts with it | Normal vote (all equal) | By rank (1, 1/2, 1/3, 1/4, 1/5) | By similarity score | Closest neighbour only |
|---|---|---|---|---|---|
| Fire | 115 | 0.087 | 0.113 | 0.087 | 0.226 |
| Environment | 134 | 0.672 | 0.701 | 0.679 | 0.463 |
| Choking | 181 | 0.691 | 0.669 | 0.680 | 0.657 |
| Burns | 68 | 0.397 | 0.412 | 0.397 | 0.574 |

Small counts: read the types with few alerts as hints only.

## 4. Limits

- Library against library with twins removed is not dev against library (dev is newer). Compare the four rows with each other, not with the scoreboard.
- Nothing was tuned on this slice: the four methods were fixed before the run. A winner would still need a dev check.
- A weighted vote can only reorder risk types the 5 neighbours already have. It cannot fix search misses.
- 'Closest only' with a neighbour that has several risk types gives the alphabetically first one (same tie rule as the vote).
