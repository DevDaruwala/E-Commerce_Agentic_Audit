"""Weighted vote on a library slice. CPU only, no model, no GPU, no dev, no test.

  python tools/run_weighted_vote.py

2,000 random library alerts (seed 0). For each: the 5 closest OTHER library alerts, without the alert itself and
without its twin_group. Four ways to combine the same 5 neighbours into ONE guess:
  vote        all neighbours weigh 1 (must equal vote_guesses in boxes/baseline.py)
  rank        weights 1, 1/2, 1/3, 1/4, 1/5
  similarity  the cosine score of each neighbour
  closest     only the closest neighbour counts
Tie rule for all four (the vote's rule): the closest neighbour that has one of the tied types wins; if it has
several, the first alphabetically. Writes reports/S7_weighted_vote.md.
"""
import os

# No GPU, few CPU threads: Block 4 may be running on this machine. Must be set before numpy / torch load.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.baseline import _macro_f1_of_rows, _tables_for, vote_guesses  # noqa: E402
from boxes.probe_groups import bootstrap_stat  # noqa: E402
from boxes.probes import BGE, V_PLAIN, library_vectors, load_library, top_k_neighbours  # noqa: E402

N, K, SEED, POOL = 2000, 5, 0, 60
OUT = ROOT / "reports" / "S7_weighted_vote.md"
RANK_WEIGHTS = [1, 1 / 2, 1 / 3, 1 / 4, 1 / 5]
FOCUS = ["Fire", "Environment", "Choking", "Burns"]
NAMES = {"vote": "Normal vote (all equal)", "rank": "By rank (1, 1/2, 1/3, 1/4, 1/5)",
         "similarity": "By similarity score", "closest": "Closest neighbour only"}


def weighted_guess(neighbour_types: list[list[str]], weights: list[float]) -> list[str]:
    """ONE guess: the risk type with the largest total weight. Ties: closest neighbour that has a tied type, then alphabetical."""
    totals = defaultdict(float)
    for types, weight in zip(neighbour_types, weights):
        for one_type in types:
            totals[one_type] += weight
    if not totals:
        return []
    top = max(totals.values())
    tied = {t for t, total in totals.items() if total >= top - 1e-12}
    for types in neighbour_types:
        candidates = sorted(set(types) & tied)
        if candidates:
            return [candidates[0]]
    return []


def pick_slice():
    """The 2,000 alerts, each with its 5 neighbour ids and cosine scores (best first)."""
    library = load_library()
    by_id = {a["index"]: a for a in library}
    table, card_numbers, row_of = library_vectors(V_PLAIN, BGE)
    rng = np.random.default_rng(SEED)
    chosen_rows = rng.permutation(len(card_numbers))
    alerts, neighbour_ids, scores, skipped = [], [], [], 0
    for start in range(0, len(chosen_rows), 500):
        block = chosen_rows[start:start + 500]
        ids, sims = top_k_neighbours(table[block], table, card_numbers, k=POOL)
        for row, id_row, sim_row in zip(block, ids, sims):
            alert = by_id[int(card_numbers[row])]
            keep = [(int(i), float(s)) for i, s in zip(id_row, sim_row)
                    if int(i) != alert["index"] and by_id[int(i)]["twin_group"] != alert["twin_group"]][:K]
            if len(keep) < K:
                skipped += 1
                continue
            alerts.append(alert)
            neighbour_ids.append([i for i, _ in keep])
            scores.append([s for _, s in keep])
            if len(alerts) == N:
                return library, by_id, alerts, neighbour_ids, scores, skipped
    raise RuntimeError(f"only {len(alerts)} alerts could get {K} neighbours")


def interval(statistic, n: int) -> str:
    estimate, low, high = bootstrap_stat(n, statistic)
    return f"{estimate:.3f} [{low:.3f}, {high:.3f}]"


def main() -> None:
    library, by_id, alerts, neighbour_ids, scores, skipped = pick_slice()
    n = len(alerts)
    print(f"{n} alerts, {skipped} skipped (fewer than {K} neighbours after removing twins)", flush=True)

    # --- checks on the slice -------------------------------------------------------------------
    for alert, ids, sims in zip(alerts, neighbour_ids, scores):
        assert len(ids) == K and len(set(ids)) == K
        assert alert["index"] not in ids
        assert all(by_id[i]["twin_group"] != alert["twin_group"] for i in ids)
        assert sims == sorted(sims, reverse=True)
    # Small hand example: closest has A, the other four have B. Normal vote -> B, rank -> A (1 vs 1/2+1/3+1/4+1/5 = 1.28: B).
    assert weighted_guess([["A"], ["B"], ["B"], ["B"], ["B"]], [1] * 5) == ["B"]
    assert weighted_guess([["A"], ["B"], ["B"]], [1, 1 / 2, 1 / 3]) == ["A"]   # 1 against 0.83: A wins by rank

    # --- the four methods ----------------------------------------------------------------------
    types_of = [[list(by_id[i]["risk_types"] or []) for i in ids] for ids in neighbour_ids]
    guesses = {
        "vote": [weighted_guess(t, [1] * K) for t in types_of],
        "rank": [weighted_guess(t, RANK_WEIGHTS) for t in types_of],
        "similarity": [weighted_guess(t, s) for t, s in zip(types_of, scores)],
        "closest": [weighted_guess(t, [1, 0, 0, 0, 0]) for t in types_of],
    }
    # The normal vote here must be exactly the project's vote.
    assert guesses["vote"] == vote_guesses(neighbour_ids, library, "risk_types"), "vote differs from vote_guesses"

    tables = {name: _tables_for(alerts, g, "risk_types") for name, g in guesses.items()}
    truths = [set(a["risk_types"] or []) for a in alerts]
    rows = np.arange(n)

    def hit_of(name): return lambda r: tables[name][2][r].mean()
    def f1_of(name): return lambda r: _macro_f1_of_rows(tables[name][0], tables[name][1], r)

    # --- main table ----------------------------------------------------------------------------
    main_rows = [[NAMES[m], interval(hit_of(m), n), interval(f1_of(m), n)] for m in guesses]

    # --- difference to the normal vote (paired) -------------------------------------------------
    diff_rows = []
    for m in ("rank", "similarity", "closest"):
        row = [NAMES[m]]
        for measure, fn in (("hit", hit_of), ("macro-F1", f1_of)):
            d, lo, hi = bootstrap_stat(n, lambda r, m=m, fn=fn: fn(m)(r) - fn("vote")(r))
            verdict = "better" if lo > 0 else "worse" if hi < 0 else "tie"
            row += [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", verdict]
        diff_rows.append(row)

    # --- recall of four risk types (first guess equals the type) -------------------------------
    recall_rows = []
    for t in FOCUS:
        has = np.array([t in truth for truth in truths])
        row = [t, int(has.sum())]
        for m in guesses:
            got = np.array([t in g for g in guesses[m]])
            row.append(f"{(got & has).sum() / max(has.sum(), 1):.3f}")
        recall_rows.append(row)

    changed = {m: sum(a != b for a, b in zip(guesses[m], guesses["vote"])) for m in ("rank", "similarity", "closest")}

    def table(header, body):
        return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in body) + "\n"

    md = ["# S7: weighted vote on a library slice", "",
          f"CPU only, no model. **{n} random library alerts** (seed {SEED}); neighbours come from the rest of the library, "
          f"with the alert itself and its twin group removed ({skipped} alerts skipped for having fewer than {K} neighbours left). "
          "Dev and test were not read. One guess per alert (the risk type with the largest total weight). "
          "Ties go to the closest neighbour that has one of the tied risk types (the vote's rule), so only the weights differ. "
          "Margins are 95% intervals (1,000 resamples, seed 0).", "",
          "## 1. First-guess hit and risk-type macro-F1", "",
          table(["Method", "Hit [95% interval]", "Macro-F1 [95% interval]"], main_rows),
          "## 2. Difference to the normal vote (paired, same alerts)", "",
          "Better or worse only when the interval does not cross 0.", "",
          table(["Method", "Hit difference", "Verdict", "Macro-F1 difference", "Verdict"], diff_rows),
          f"Guesses that differ from the normal vote: rank {changed['rank']}, similarity {changed['similarity']}, closest {changed['closest']} of {n}.", "",
          "## 3. Recall (of the alerts that truly have the risk type, the share where the first guess is it)", "",
          table(["Risk type", "Alerts with it", *[NAMES[m] for m in guesses]], recall_rows),
          "Small counts: read the types with few alerts as hints only.", "",
          "## 4. Limits", "",
          "- Library against library with twins removed is not dev against library (dev is newer). Compare the four rows with each other, "
          "not with the scoreboard.",
          "- Nothing was tuned on this slice: the four methods were fixed before the run. A winner would still need a dev check.",
          "- A weighted vote can only reorder risk types the 5 neighbours already have. It cannot fix search misses.",
          "- 'Closest only' with a neighbour that has several risk types gives the alphabetically first one (same tie rule as the vote).", ""]
    OUT.write_text("\n".join(md))
    print("\n".join(md))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
