"""Search misses: does looking wider help? CPU only, no model, no GPU, no dev, no test.

  python tools/search_misses.py

The same 2,000 random library alerts as tools/run_weighted_vote.py (seed 0). For each alert the closest 20 OTHER
library alerts (without the alert itself and without its twin_group). For k = 5, 10, 20 we ask: is a true risk type of
the alert among the risk types of the closest k neighbours? Measuring only: no vote or LLM is re-scored here.
Writes reports/S7_search_misses.md (section "Search misses: does looking wider help?").
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import statistics  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from boxes.probe_groups import bootstrap_stat  # noqa: E402
from boxes.probes import BGE, V_PLAIN, library_vectors, load_library, top_k_neighbours  # noqa: E402

N, MIN_K, MAX_K, SEED, POOL = 2000, 5, 20, 0, 100
KS = (5, 10, 20)
REPORT = ROOT / "reports" / "S7_search_misses.md"
HEADING = "## Search misses: does looking wider help?"
FOCUS = ["Cuts", "Asphyxiation", "Microbiological", "Health risk / other", "Fire"]


# ---- small pure helpers (tested in tests/test_search_misses.py) ---------------------------------------------
def found_at(true: set, neighbour_types: list[list[str]], k: int) -> bool:
    """A true risk type is among the risk types of the closest k neighbours."""
    return any(set(types) & true for types in neighbour_types[:k])


def first_true_rank(true: set, neighbour_types: list[list[str]]) -> int | None:
    """1-based rank of the closest neighbour that has a true risk type; None if no neighbour has one."""
    for rank, types in enumerate(neighbour_types, start=1):
        if set(types) & true:
            return rank
    return None


def types_in(neighbour_types: list[list[str]], k: int) -> set:
    return {t for types in neighbour_types[:k] for t in types}


def wrong_types(true: set, neighbour_types: list[list[str]], k: int) -> set:
    """Risk types in the closest k neighbours that the alert does not have."""
    return types_in(neighbour_types, k) - true


def replace_section(text: str, heading: str, section: str) -> str:
    """Put `section` (which starts with `heading`) in place of the old section with that heading, or at the end."""
    start = text.find(heading)
    if start == -1:
        return text.rstrip("\n") + "\n\n" + section.rstrip("\n") + "\n"
    end = text.find("\n## ", start + len(heading))
    tail = "" if end == -1 else text[end + 1:]
    return text[:start] + section.rstrip("\n") + "\n" + ("\n" + tail if tail else "")


def table(header, body):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in r) + " |" for r in body) + "\n"


# ---- the slice: same alerts as run_weighted_vote.pick_slice, but keeping up to 20 neighbours ---------------
def pick_slice_deep():
    library = load_library()
    by_id = {a["index"]: a for a in library}
    vectors, card_numbers, _ = library_vectors(V_PLAIN, BGE)
    chosen_rows = np.random.default_rng(SEED).permutation(len(card_numbers))
    alerts, neighbour_ids, skipped = [], [], 0
    for start in range(0, len(chosen_rows), 500):
        block = chosen_rows[start:start + 500]
        ids, _sims = top_k_neighbours(vectors[block], vectors, card_numbers, k=POOL)
        for row, id_row in zip(block, ids):
            alert = by_id[int(card_numbers[row])]
            keep = [int(i) for i in id_row
                    if int(i) != alert["index"] and by_id[int(i)]["twin_group"] != alert["twin_group"]][:MAX_K]
            if len(keep) < MIN_K:
                skipped += 1
                continue
            alerts.append(alert)
            neighbour_ids.append(keep)
            if len(alerts) == N:
                return by_id, alerts, neighbour_ids, skipped
    raise RuntimeError(f"only {len(alerts)} alerts could get {MIN_K} neighbours")


def pct(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    by_id, alerts, neighbour_ids, skipped = pick_slice_deep()
    n = len(alerts)
    print(f"{n} alerts, {skipped} skipped", flush=True)

    # --- check: the same alerts and the same first 5 neighbours as the weighted-vote run -------------------
    import run_weighted_vote as rwv
    _, _, alerts_5, ids_5, _, _ = rwv.pick_slice()
    assert [a["index"] for a in alerts] == [a["index"] for a in alerts_5], "not the same 2,000 alerts"
    assert [ids[:5] for ids in neighbour_ids] == ids_5, "not the same first 5 neighbours"
    short = sum(len(ids) < MAX_K for ids in neighbour_ids)

    truths = [set(a["risk_types"] or []) for a in alerts]
    ntypes = [[list(by_id[i]["risk_types"] or []) for i in ids] for ids in neighbour_ids]
    found = {k: np.array([found_at(t, nt, k) for t, nt in zip(truths, ntypes)]) for k in KS}
    assert (found[5] <= found[10]).all() and (found[10] <= found[20]).all()

    md = [HEADING, "",
          f"Library only (never dev, test closed), the same {n} alerts as the weighted-vote run, checked equal in the code "
          f"(same alerts, same first 5 neighbours). Neighbours = the closest other library alerts without the alert itself and "
          f"without its twin_group. {short} alerts have fewer than {MAX_K} neighbours left (they count with the neighbours they have). "
          f"Measuring only: nothing is re-scored with the longer list.", "",
          "**Found** = a true risk type of the alert is among the risk types of the closest k neighbours (one is enough).", ""]

    # --- 1. overall ----------------------------------------------------------------------------------------
    rows = []
    for k in KS:
        e, lo, hi = bootstrap_stat(n, lambda r, k=k: found[k][r].mean())
        rows.append([k, int(found[k].sum()), n - int(found[k].sum()), f"{e:.3f} [{lo:.3f}, {hi:.3f}]"])
    md += ["### 1. Overall: is a true risk type among the closest k neighbours?", "",
           table(["Closest k", "Found", "Missed", "Found share [95%]"], rows)]

    # --- 2. moves ------------------------------------------------------------------------------------------
    m510 = int((~found[5] & found[10]).sum())
    m1020 = int((~found[10] & found[20]).sum())
    m520 = int((~found[5] & found[20]).sum())
    md += ["### 2. Alerts that move", "",
           table(["Move", "Alerts"], [
               ["missed at 5, found at 10", m510],
               ["missed at 10, found at 20", m1020],
               ["missed at 5, found at 20 (both steps)", m520],
               ["still missed at 20", int((~found[20]).sum())]]),
           f"Check: found(10) - found(5) = {int(found[10].sum() - found[5].sum())}, equals the first row.", ""]
    assert m510 == int(found[10].sum() - found[5].sum())

    # --- 3. per risk type ----------------------------------------------------------------------------------
    counts = Counter(t for tr in truths for t in tr)
    rows = []
    for t, c in counts.most_common():
        has = [i for i, tr in enumerate(truths) if t in tr]
        f = {k: sum(t in types_in(ntypes[i], k) for i in has) for k in KS}
        m5, m10 = [sum(t not in types_in(ntypes[i], a) and t in types_in(ntypes[i], b) for i in has) for a, b in ((5, 10), (10, 20))]
        rows.append([f"**{t}**" if t in FOCUS else t, c] + [f"{f[k] / c:.3f}" for k in KS] + [m5, m10, c - f[20]])
    md += ["### 3. Per risk type: of the alerts that truly have it, how often is that risk type among the neighbours' types?", "",
           "Bold = the focus risk types. An alert with two true risk types counts in both rows.", "",
           table(["Risk type", "Alerts with it", "Found at 5", "Found at 10", "Found at 20",
                  "Moved 5 to 10", "Moved 10 to 20", "Still missed at 20"], rows)]

    # --- 4. depth of the late finds ------------------------------------------------------------------------
    firsts = [first_true_rank(t, nt) for t, nt in zip(truths, ntypes)]
    late = {"6-10 (missed at 5, found at 10)": [r for r in firsts if r and 6 <= r <= 10],
            "11-20 (missed at 10, found at 20)": [r for r in firsts if r and 11 <= r <= 20]}
    rows = []
    for name, ranks in late.items():
        rows.append([name, len(ranks), f"{statistics.mean(ranks):.1f}" if ranks else "n/a",
                     f"{statistics.median(ranks):g}" if ranks else "n/a", dict(sorted(Counter(ranks).items())) or "-"])
    assert len(late["6-10 (missed at 5, found at 10)"]) == m510 and len(late["11-20 (missed at 10, found at 20)"]) == m1020
    late_idx = [i for i, r in enumerate(firsts) if r and 6 <= r <= 10]
    llm_route = [i for i in late_idx if len({frozenset(t) for t in ntypes[i][:5]}) > 1]
    md_route = [f"Of the {len(late_idx)} alerts found only at 6-10, **{len(llm_route)}** are on the LLM route anyway "
                f"(their closest 5 neighbours do not all have the same set of risk types) and {len(late_idx) - len(llm_route)} "
                f"are on the vote route (all 5 agree on a wrong set, so the LLM is never called). Simple rule: 5 neighbours, same set; "
                f"the full router also sends empty sets, \"Other\" and neighbours without a risk text to the LLM.", ""]
    md += ["### 4. How far down does the first true risk type sit when it is found late?", "",
           "Rank = position of the closest neighbour that carries a true risk type (1 = closest).", "",
           table(["Found only at rank", "Alerts", "Mean rank", "Median rank", "Alerts per rank"], rows)]
    md += md_route

    # --- 5. cost of looking wider --------------------------------------------------------------------------
    rows = []
    for k in KS:
        wrong = [len(wrong_types(t, nt, k)) for t, nt in zip(truths, ntypes)]
        distinct = [len(types_in(nt, k)) for nt in ntypes]
        rows.append([k, f"{statistics.mean(distinct):.2f}", f"{statistics.mean(wrong):.2f}",
                     f"{np.mean([w == 0 for w in wrong]):.3f}"])
    moved = [i for i in range(n) if not found[5][i] and found[10][i]]
    own = lambda i, k: len(wrong_types(truths[i], ntypes[i], k))  # noqa: E731
    md += ["### 5. What the longer list costs: extra wrong risk types", "",
           table(["Closest k", "Distinct risk types in the list (mean per alert)", "Of them wrong (mean per alert)",
                  "Alerts with no wrong risk type"], rows)]
    if moved:
        md += [f"For the {len(moved)} alerts that move from missed at 5 to found at 10: wrong risk types in the 5-list "
               f"{statistics.mean(own(i, 5) for i in moved):.2f}, in the 10-list {statistics.mean(own(i, 10) for i in moved):.2f} "
               f"(adds {statistics.mean(own(i, 10) - own(i, 5) for i in moved):.2f} on average).", ""]
    allrows = [[a, b, f"{statistics.mean(own(i, b) - own(i, a) for i in range(n)):.2f}"] for a, b in ((5, 10), (10, 20), (5, 20))]
    md += ["Wrong risk types added on average, over all alerts:", "", table(["From k", "To k", "Wrong types added"], allrows)]

    section = "\n".join(md)
    text = REPORT.read_text() if REPORT.exists() else "# S7 search misses\n"
    REPORT.write_text(replace_section(text, HEADING, section))
    print(section)
    print(f"\nwritten into {REPORT}")


if __name__ == "__main__":
    main()
