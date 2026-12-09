# S7 search misses

## Search misses: does looking wider help?

Library only (never dev, test closed), the same 2000 alerts as the weighted-vote run, checked equal in the code (same alerts, same first 5 neighbours). Neighbours = the closest other library alerts without the alert itself and without its twin_group. 0 alerts have fewer than 20 neighbours left (they count with the neighbours they have). Measuring only: nothing is re-scored with the longer list.

**Found** = a true risk type of the alert is among the risk types of the closest k neighbours (one is enough).

### 1. Overall: is a true risk type among the closest k neighbours?

| Closest k | Found | Missed | Found share [95%] |
|---|---|---|---|
| 5 | 1934 | 66 | 0.967 [0.960, 0.975] |
| 10 | 1966 | 34 | 0.983 [0.978, 0.989] |
| 20 | 1979 | 21 | 0.990 [0.985, 0.994] |

### 2. Alerts that move

| Move | Alerts |
|---|---|
| missed at 5, found at 10 | 32 |
| missed at 10, found at 20 | 13 |
| missed at 5, found at 20 (both steps) | 45 |
| still missed at 20 | 21 |

Check: found(10) - found(5) = 32, equals the first row.

### 3. Per risk type: of the alerts that truly have it, how often is that risk type among the neighbours' types?

Bold = the focus risk types. An alert with two true risk types counts in both rows.

| Risk type | Alerts with it | Found at 5 | Found at 10 | Found at 20 | Moved 5 to 10 | Moved 10 to 20 | Still missed at 20 |
|---|---|---|---|---|---|---|---|
| Chemical | 1061 | 0.988 | 0.995 | 0.999 | 8 | 4 | 1 |
| Injuries | 363 | 0.970 | 0.986 | 0.986 | 6 | 0 | 5 |
| Choking | 181 | 0.895 | 0.972 | 0.983 | 14 | 2 | 3 |
| Electric shock | 164 | 0.970 | 0.994 | 1.000 | 4 | 1 | 0 |
| Environment | 134 | 0.896 | 0.910 | 0.948 | 2 | 5 | 7 |
| **Fire** | 115 | 0.783 | 0.922 | 0.965 | 16 | 5 | 4 |
| Strangulation | 72 | 0.875 | 0.903 | 0.972 | 2 | 5 | 2 |
| Burns | 68 | 0.824 | 0.838 | 0.853 | 1 | 1 | 10 |
| Suffocation | 25 | 0.520 | 0.600 | 0.760 | 2 | 4 | 6 |
| Damage to sight | 22 | 0.818 | 0.864 | 0.909 | 1 | 1 | 2 |
| **Health risk / other** | 18 | 0.833 | 0.833 | 0.833 | 0 | 0 | 3 |
| **Cuts** | 18 | 0.889 | 0.889 | 0.944 | 0 | 1 | 1 |
| **Microbiological** | 16 | 0.688 | 0.688 | 0.750 | 0 | 1 | 4 |
| Drowning | 12 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| Entrapment | 10 | 0.500 | 0.500 | 0.600 | 0 | 1 | 4 |
| Damage to hearing | 10 | 0.700 | 0.800 | 1.000 | 1 | 2 | 0 |
| **Asphyxiation** | 3 | 0.667 | 0.667 | 0.667 | 0 | 0 | 1 |
| Other | 2 | 0.500 | 0.500 | 0.500 | 0 | 0 | 1 |

### 4. How far down does the first true risk type sit when it is found late?

Rank = position of the closest neighbour that carries a true risk type (1 = closest).

| Found only at rank | Alerts | Mean rank | Median rank | Alerts per rank |
|---|---|---|---|---|
| 6-10 (missed at 5, found at 10) | 32 | 7.5 | 7 | {6: 9, 7: 11, 8: 3, 9: 4, 10: 5} |
| 11-20 (missed at 10, found at 20) | 13 | 13.2 | 13 | {11: 2, 12: 1, 13: 4, 14: 5, 15: 1} |

Of the 32 alerts found only at 6-10, **25** are on the LLM route anyway (their closest 5 neighbours do not all have the same set of risk types) and 7 are on the vote route (all 5 agree on a wrong set, so the LLM is never called). Simple rule: 5 neighbours, same set; the full router also sends empty sets, "Other" and neighbours without a risk text to the LLM.

### 5. What the longer list costs: extra wrong risk types

| Closest k | Distinct risk types in the list (mean per alert) | Of them wrong (mean per alert) | Alerts with no wrong risk type |
|---|---|---|---|
| 5 | 1.74 | 0.66 | 0.614 |
| 10 | 2.11 | 1.01 | 0.517 |
| 20 | 2.62 | 1.50 | 0.430 |

For the 32 alerts that move from missed at 5 to found at 10: wrong risk types in the 5-list 2.44, in the 10-list 3.16 (adds 0.72 on average).

Wrong risk types added on average, over all alerts:

| From k | To k | Wrong types added |
|---|---|---|
| 5 | 10 | 0.35 |
| 10 | 20 | 0.49 |
| 5 | 20 | 0.84 |
