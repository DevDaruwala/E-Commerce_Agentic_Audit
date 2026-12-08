# S6: qwen and Gemini against the vote (dev)

Plain-language summary of one overnight run. Scored on **dev** only (the 50 codebook alerts left out; test never opened). Every model answer is turned into guesses and marked by the same `scorecard` and `compare_methods` as the vote. 'Risk type' is what the code calls 'danger'.

- Local model: qwen2.5:7b through Ollama, temperature 0, 8,192-token window, on the laptop GPU.
- Gemini, two models (the model in `.env`, gemini-2.5-flash, is no longer available to new keys, so `.env` was not changed and the model name was passed for the run instead): `gemini-3.5-flash` is the stronger one, but the FREE tier allows only 20 requests per day per model, so it finished just the 17 alerts of the 30-alert trial (section 5) before the quota ran out. `gemini-3.5-flash-lite` has a larger quota and is the Gemini that was run on dev. Temperature 0 was requested; the library warned that these models may ignore it. The two Gemini models are never mixed in one row.
- Alerts were run in one fixed random order, so a model that did not finish still has a fair random sample.
- A failed or empty answer counts as a miss. 'One guess' = the first listed risk type and the first listed law. 'Multi' = everything the model listed (easier to hit, so read it as extra information).

## 1. Scores (view: All alerts)

**qwen2.5:7b (local)**: 1608 alerts finished (the vote is re-scored on exactly these)

| System (same alerts) | Alerts | Risk type hit | Risk type macro-F1 | Law hit | Law macro-F1 |
|---|---|---|---|---|---|
| Vote (5 neighbours) | 1608 | 0.813 | 0.433 | 0.899 | 0.648 |
| qwen2.5:7b (local), one guess | 1608 | 0.686 | 0.457 | 0.508 | 0.396 |
| qwen2.5:7b (local), multi | 1608 | 0.790 | 0.432 | 0.521 | 0.449 |

**gemini-3.5-flash**: no finished alerts.

**gemini-3.5-flash-lite**: 955 alerts finished (the vote is re-scored on exactly these)

| System (same alerts) | Alerts | Risk type hit | Risk type macro-F1 | Law hit | Law macro-F1 |
|---|---|---|---|---|---|
| Vote (5 neighbours) | 955 | 0.817 | 0.408 | 0.894 | 0.698 |
| gemini-3.5-flash-lite, one guess | 955 | 0.785 | 0.485 | 0.876 | 0.654 |
| gemini-3.5-flash-lite, multi | 955 | 0.892 | 0.481 | 0.923 | 0.726 |

## 2. Model minus vote, with 95% margin of error (one guess)

Better / worse only when the interval does not cross 0 (paired bootstrap, 1,000 resamples, seed 0).

**qwen2.5:7b (local)**

| View | Measure | Vote | Model | Difference | 95% interval | Verdict |
|---|---|---|---|---|---|---|
| All | risk type hit rate | 0.813 | 0.686 | -0.127 | [-0.147, -0.108] | worse |
| All | risk type macro-F1 | 0.433 | 0.457 | +0.024 | [-0.015, +0.053] | tie |
| Without copies | risk type hit rate | 0.790 | 0.691 | -0.098 | [-0.122, -0.074] | worse |
| Without copies | risk type macro-F1 | 0.434 | 0.461 | +0.027 | [-0.012, +0.057] | tie |
| All | law hit rate | 0.899 | 0.508 | -0.391 | [-0.415, -0.366] | worse |
| All | law macro-F1 | 0.648 | 0.396 | -0.252 | [-0.334, -0.206] | worse |
| Without copies | law hit rate | 0.871 | 0.465 | -0.406 | [-0.433, -0.376] | worse |
| Without copies | law macro-F1 | 0.638 | 0.391 | -0.247 | [-0.325, -0.195] | worse |

**gemini-3.5-flash-lite**

| View | Measure | Vote | Model | Difference | 95% interval | Verdict |
|---|---|---|---|---|---|---|
| All | risk type hit rate | 0.817 | 0.785 | -0.031 | [-0.053, -0.010] | worse |
| All | risk type macro-F1 | 0.408 | 0.485 | +0.077 | [+0.023, +0.150] | better |
| Without copies | risk type hit rate | 0.793 | 0.779 | -0.014 | [-0.037, +0.010] | tie |
| Without copies | risk type macro-F1 | 0.410 | 0.489 | +0.079 | [+0.021, +0.148] | better |
| All | law hit rate | 0.894 | 0.876 | -0.018 | [-0.035, -0.001] | worse |
| All | law macro-F1 | 0.698 | 0.654 | -0.044 | [-0.076, -0.022] | worse |
| Without copies | law hit rate | 0.862 | 0.846 | -0.015 | [-0.037, +0.004] | tie |
| Without copies | law macro-F1 | 0.691 | 0.646 | -0.046 | [-0.081, -0.019] | worse |

## 3. S7 pass test

Written before any score: a model wins only if the whole 95% interval of (model risk type macro-F1 minus vote risk type macro-F1) on dev, view All, is above 0. Otherwise it is a tie and we keep the vote.

- **qwen2.5:7b (local)**, one guess: TIE (keep the vote): difference +0.024, 95% interval [-0.015, +0.053]
- **qwen2.5:7b (local)**, multi: TIE (keep the vote): difference -0.001, 95% interval [-0.042, +0.040]
- **gemini-3.5-flash-lite**, one guess: PASS (model wins): difference +0.077, 95% interval [+0.023, +0.150]
- **gemini-3.5-flash-lite**, multi: PASS (model wins): difference +0.073, 95% interval [+0.017, +0.154]

Caution: a model that did not finish dev is scored on a random sample of dev (see 'Alerts finished' in section 1). A PASS on a partial run has to be confirmed on all of dev before S7 relies on it.

## 4. Failures, time and size

| Model | Alerts finished | Failed (no valid answer) | 'Not enough information' | Quote or id check failed | Seconds per alert (mean / median) | Tokens in / out (mean) |
|---|---|---|---|---|---|---|
| qwen2.5:7b (local) | 1608 | 12.7% | 0.0% | 10.8% | 7.1 / 6.6 | 4229 / 158 |
| gemini-3.5-flash-lite | 955 | 0.0% | 3.9% | 0.1% | 4.8 / 1.5 | 4279 / 214 |

Seconds include waiting and retries (for Gemini, 429 waits). 'Failed' means the reply did not pass the RiskAssessment form or the call errored; the raw reply is kept in the log. 'Check failed' = a quote not in the description or a neighbour id that was not given.

## 5. The small trial (the same 17 random dev alerts for every model shown, one guess)

| System | Risk type hit | Risk type macro-F1 | Law hit | Law macro-F1 |
|---|---|---|---|---|
| Vote | 0.824 | 0.672 | 0.882 | 0.958 |
| qwen2.5:7b (local) | 0.765 | 0.661 | 0.529 | 0.645 |
| gemini-3.5-flash | 0.882 | 0.689 | 0.941 | 0.981 |

Too few alerts for any verdict; this was a check that the pipeline works.

## 6. Five examples (gemini-3.5-flash-lite against the vote, risk type)

On the finished alerts the model beat the vote on 43 and lost to it on 73.

- **Model beat the vote**, alert 13079: Plastic toy figure. "Mini toy figure with a lightsabre, intended for a building block set. Product sold online, in particular via Amazon." True: Choking. Vote said Chemical; model said Choking.
- **Model beat the vote**, alert 13186: Furniture set. "Seating, folding furniture and tables for camping." True: Injuries. Vote said Entrapment; model said Injuries.
- **Model beat the vote**, alert 12279: Toy rings. "Plastic toy rings with effigies of animals from the show Miraculous sold within a magazine." True: Chemical. Vote said Choking; model said Chemical.
- **Model lost to the vote**, alert 12750: Soother holder. "White soother holder made of white laces, with a wooden clip in the shape of a flower in one end and two white buttons in the other end to fasten a pacifier. Pr" True: Choking. Vote said Choking; model said Strangulation.
- **Model lost to the vote**, alert 13504: Pool-water treatment. "Green pool-water recovery treatment granules, 5 kg. Product sold online, in particular via Amazon." True: Chemical. Vote said Chemical; model said nothing.

## 7. Clue in the description (your hand labels, the 50 codebook alerts only)

Your labels exist only for the 50 alerts that the codebook was written from, so they are left out of every score above. This table is a side look and is **optimistic**: the rules were written while reading these alerts. Risk type hit rate, one guess, over the alerts each model finished (n). Gemini models did not finish all 50 (daily quota).

| Clue in description | Alerts | Vote | qwen2.5:7b (local) | gemini-3.5-flash | gemini-3.5-flash-lite |
|---|---|---|---|---|---|
| yes | 3 | 1.00 (n=3) | 1.00 (n=3) | n/a | n/a |
| partly | 18 | 0.83 (n=18) | 0.78 (n=18) | n/a | n/a |
| no | 29 | 0.76 (n=29) | 0.52 (n=29) | n/a | 1.00 (n=2) |


Near-copies (same words as a library alert): 399 of 1608 scored alerts. Section 2 shows the 'Without copies' view next to 'All'.
