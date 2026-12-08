"""Score the Block 4 runs (vote, qwen2.5, qwen3) on the same library alerts. CPU only.

  python tools/score_block4.py            print the tables
  python tools/score_block4.py --write    also write reports/S7_block4.md

Only alerts finished by EVERY system that has a file are scored (so a run in progress is scored on a fair common set).
A failed form counts as an empty guess (a miss). One guess = first listed risk type; multi = every kept risk type.
Margins: 95% bootstrap over alerts (1,000 resamples, seed 0), same helpers as compare_methods. Library only, no verdict.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # never touch the GPU (a model may be running)
os.environ["OMP_NUM_THREADS"] = "2"

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.baseline import _macro_f1_of_rows, _tables_for  # noqa: E402
from boxes.probe_groups import bootstrap_stat  # noqa: E402
from boxes.probes import load_library  # noqa: E402
from boxes.scorecard import VIEWS  # noqa: E402,F401

RUNS = ROOT / "reports" / "s7_runs"
OUT = ROOT / "reports" / "S7_block4.md"
FILES = {"vote": "block4_vote.jsonl", "qwen2.5:7b": "block4_qwen25.jsonl", "qwen3:8b": "block4_qwen3.jsonl",
         "gemini": "block4_gemini.jsonl"}
FOCUS = ["Fire", "Environment"]


def read(path: Path) -> dict[int, dict]:
    return {json.loads(l)["alert_id"]: json.loads(l) for l in open(path) if l.strip()}


def guesses_of(system: str, rec: dict, multi: bool) -> list[str]:
    if system == "vote":
        return list(rec["risk_types"])
    if not rec["ok"]:
        return []
    types = [c["danger"] for c in rec["assessment"]["dangers"]]
    return list(dict.fromkeys(types)) if multi else types[:1]


def ci(statistic, n: int) -> str:
    e, lo, hi = bootstrap_stat(n, statistic)
    return f"{e:.3f} [{lo:.3f}, {hi:.3f}]"


def table(header, body):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in r) + " |" for r in body) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--out", default=None, help="report path (default reports/S7_block4.md)")
    parser.add_argument("--systems", nargs="+", default=[s for s in FILES if s != "gemini"], choices=list(FILES), help="score only these (default: all that have a file)")
    args = parser.parse_args()

    logs = {s: read(RUNS / FILES[s]) for s in args.systems if (RUNS / FILES[s]).exists()}
    common = sorted(set.intersection(*[set(l) for l in logs.values()]))
    by_id = {a["index"]: a for a in load_library()}
    alerts = [by_id[i] for i in common]
    n = len(alerts)
    truths = [set(a["risk_types"] or []) for a in alerts]
    systems = list(logs)

    one = {s: [guesses_of(s, logs[s][i], False) for i in common] for s in systems}
    multi = {s: [guesses_of(s, logs[s][i], True) for i in common] for s in systems}
    t1 = {s: _tables_for(alerts, one[s], "risk_types") for s in systems}
    tm = {s: _tables_for(alerts, multi[s], "risk_types") for s in systems}

    def hit(t, s): return lambda r: t[s][2][r].mean()
    def f1(t, s): return lambda r: _macro_f1_of_rows(t[s][0], t[s][1], r)

    md = ["# S7 Block 4: vote, qwen2.5:7b and qwen3:8b on 100 library alerts", "",
          f"Library only (no dev, no test). **{n} alerts** scored (seed 0, the alert and its twin group removed from its 5 neighbours; "
          "the same neighbours for all systems). One guess = first listed risk type; multi = every kept risk type. "
          "A failed form counts as a miss. Margins: 95% bootstrap, 1,000 resamples. Systems scored: " + ", ".join(systems) + ".", ""]

    md += ["## 1. Hit and macro-F1 (one guess)", "",
           table(["System", "First-guess hit [95%]", "Risk-type macro-F1 [95%]"],
                 [[s, ci(hit(t1, s), n), ci(f1(t1, s), n)] for s in systems]),
           "## 2. Multi view (all kept risk types; easier to hit, read as extra)", "",
           table(["System", "Hit [95%]", "Macro-F1 [95%]"],
                 [[s, ci(hit(tm, s), n), ci(f1(tm, s), n)] for s in systems if s != "vote"]),
           "## 3. Model minus vote (one guess, paired)", ""]
    rows = []
    for s in systems:
        if s == "vote":
            continue
        row = [s]
        for fn in (hit, f1):
            d, lo, hi = bootstrap_stat(n, lambda r, s=s, fn=fn: fn(t1, s)(r) - fn(t1, "vote")(r))
            row += [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", "better" if lo > 0 else "worse" if hi < 0 else "tie"]
        rows.append(row)
    md += [table(["System", "Hit diff", "Verdict", "Macro-F1 diff", "Verdict"], rows),
           "Library slice, so no S7 pass/fail verdict: this only says which model deserves the dev run.", ""]

    # recall
    rows = []
    for t in FOCUS:
        has = np.array([t in tr for tr in truths])
        for label, g in (("one guess", one), ("multi", multi)):
            rows.append([t, int(has.sum()), label] + [f"{np.mean([t in g[s][k] for k in np.flatnonzero(has)]):.3f}" if has.sum() else "n/a"
                                                       for s in systems])
    md += ["## 4. Fire and Environment recall", "", table(["Risk type", "Alerts with it", "View", *systems], rows),
           "Very few alerts per type: hints only.", ""]

    # reliability and cost
    rows = []
    for s in systems:
        if s == "vote":
            continue
        recs = [logs[s][i] for i in common]
        llm = [r for r in recs if r["decided_by"] != "vote"]
        fails = sum(not r["ok"] for r in recs)
        rep = {k: sum((r["repairs"] or {}).get(k, 0) for r in recs) for k in ("retries", "yes_downgraded", "drop_undone", "merges", "clue_ignored", "skipped")}
        rows.append([s, f"{fails} ({fails / n:.0%})", rep["retries"], rep["yes_downgraded"], rep["drop_undone"], rep["merges"],
                     rep["clue_ignored"], rep["skipped"], f"{sum(r['decided_by'] == 'vote' for r in recs)} of {n}",
                     f"{statistics.mean(r['seconds'] for r in recs):.1f}",
                     f"{statistics.mean(r['seconds'] for r in llm):.1f}" if llm else "n/a"])
    md += ["## 5. Failures, repairs, route and time", "",
           table(["System", "Failed forms", "Retries", "yes_downgraded", "drop_undone", "merges", "clue_ignored", "skipped risk types",
                  "On the vote route", "Seconds per alert (all)", "Seconds per LLM-route alert"], rows),
           "Repair counts are summed over the alerts. The vote route gives the same answer in both models (the code fills it).", ""]

    if "gemini" in systems:
        rows = []
        for k, i in enumerate(common):
            if one["gemini"][k] != one["vote"][k]:
                a = alerts[k]
                right = {s: bool(set(one[s][k]) & truths[k]) for s in ("vote", "gemini")}
                who = "both" if all(right.values()) else "Gemini" if right["gemini"] else "vote" if right["vote"] else "neither"
                rows.append([i, f"{a['category']} \| {a['product']}", ", ".join(sorted(truths[k])), ", ".join(one["vote"][k]) or "-",
                             ", ".join(one["qwen2.5:7b"][k]) or "-" if "qwen2.5:7b" in one else "n/a", ", ".join(one["gemini"][k]) or "failed", who])
        md += [f"## 6. Every alert where Gemini's first guess differs from the vote ({len(rows)} of {n})", "",
               table(["Alert", "Product", "True risk types", "Vote", "qwen2.5", "Gemini", "Who was right"], rows) if rows else "None.\n",
               "Gemini wins " + str(sum(r[-1] == "Gemini" for r in rows)) + ", vote wins " + str(sum(r[-1] == "vote" for r in rows)) +
               ", both right " + str(sum(r[-1] == "both" for r in rows)) + ", neither " + str(sum(r[-1] == "neither" for r in rows)) + ".", ""]

    text = "\n".join(md)
    print(text)
    if args.write:
        out = Path(args.out) if args.out else OUT
        out.write_text(text)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
