"""Score the S7 dev run and write reports/S7_dev.md. CPU only; safe to run while the run is still going.

  python tools/score_s7_dev.py [--tag test] [--no-write]

Systems: vote (frozen), voterank, qwen2.5:7b, qwen3:8b, and for each LLM a "gated" variant scored from the saved answers:
the LLM may change the vote's first guess ONLY when its first kept risk type has match "yes" with product pieces
(evidence_type "product", i.e. a candidate_quote from the description). Otherwise the frozen vote's first guess stays.

One guess = first listed risk type. A failed LLM form = empty guess = miss (in the gated variant it falls back to the vote).
Margins: 95% bootstrap over alerts, 1,000 resamples, seed 0, the same helpers compare_methods uses.
The S7 pass test: PASS only if the whole 95% interval of (system macro-F1 minus frozen-vote macro-F1), view All, is above 0;
FAIL if it is entirely below 0; otherwise TIE and the vote is kept. Dev only; the test split is never read.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.baseline import _macro_f1_of_rows, _tables_for  # noqa: E402
from boxes.probe_groups import bootstrap_stat  # noqa: E402
from boxes.probes import load_dev  # noqa: E402

RUNS = ROOT / "reports" / "s7_runs"
OUT = ROOT / "reports" / "S7_dev.md"
FILES = {"vote": "vote", "voterank": "voterank", "qwen2.5:7b": "qwen25", "qwen3:8b": "qwen3"}
LLMS = ["qwen2.5:7b", "qwen3:8b"]
FOCUS = ["Fire", "Environment"]


def read(path: Path) -> dict[int, dict]:
    return {json.loads(l)["alert_id"]: json.loads(l) for l in open(path) if l.strip()} if path.exists() else {}


def llm_guess(rec: dict, multi: bool) -> list[str]:
    """What the LLM guessed: the first kept risk type (one) or all kept risk types (multi). A failed form is empty."""
    if not rec["ok"]:
        return []
    types = [c["danger"] for c in rec["assessment"]["dangers"]]
    return list(dict.fromkeys(types)) if multi else types[:1]


def gated_guess(rec: dict, vote_guess: list[str]) -> list[str]:
    """The LLM's first risk type only when it is match "yes" with product pieces; otherwise the frozen vote's first guess."""
    if rec["ok"] and rec["assessment"]["dangers"]:
        first = rec["assessment"]["dangers"][0]
        if first["match"] == "yes" and first["evidence_type"] == "product":
            return [first["danger"]]
    return list(vote_guess)


def verdict(low: float, high: float) -> str:
    return "PASS" if low > 0 else "FAIL" if high < 0 else "TIE"


def table(header, body):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in r) + " |" for r in body) + "\n"


class Scored:
    """The guesses of every system on one common set of alerts, with the one-hot tables the bootstrap needs."""

    def __init__(self, alerts: list[dict], guesses: dict[str, list[list[str]]]):
        self.alerts, self.guesses, self.n = alerts, guesses, len(alerts)
        self.tables = {s: _tables_for(alerts, g, "risk_types") for s, g in guesses.items()}
        self.truths = [set(a["risk_types"] or []) for a in alerts]

    def hit(self, s): return lambda r: self.tables[s][2][r].mean()
    def f1(self, s): return lambda r: _macro_f1_of_rows(self.tables[s][0], self.tables[s][1], r)

    def ci(self, fn) -> str:
        e, lo, hi = bootstrap_stat(self.n, fn)
        return f"{e:.3f} [{lo:.3f}, {hi:.3f}]"

    def diff(self, s, base, fn=None):
        fn = fn or self.f1
        return bootstrap_stat(self.n, lambda r: fn(s)(r) - fn(base)(r))

    def recall(self, s, risk_type) -> str:
        has = [k for k, t in enumerate(self.truths) if risk_type in t]
        return f"{np.mean([risk_type in self.guesses[s][k] for k in has]):.3f}" if has else "n/a"


def build(systems: list[str], logs: dict, dev_by_id: dict) -> tuple[Scored, list[int]]:
    """Score the systems that have lines on the alerts finished by ALL of them."""
    common = sorted(set.intersection(*[set(logs[s]) for s in systems]))
    alerts = [dev_by_id[i] for i in common]
    guesses = {}
    for s in systems:
        if s in ("vote", "voterank"):
            guesses[s] = [list(logs[s][i]["risk_types"]) for i in common]
        else:
            guesses[s] = [llm_guess(logs[s][i], False) for i in common]
    for s in LLMS:
        if s in systems and "vote" in systems:
            guesses[f"{s} gated"] = [gated_guess(logs[s][i], logs["vote"][i]["risk_types"]) for i in common]
            guesses[f"{s} multi"] = [llm_guess(logs[s][i], True) for i in common]
    return Scored(alerts, guesses), common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="", help="read s7dev_<tag>_*.jsonl (a test run)")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    prefix = f"s7dev_{args.tag}_" if args.tag else "s7dev_"
    logs = {s: read(RUNS / f"{prefix}{f}.jsonl") for s, f in FILES.items()}
    logs = {s: l for s, l in logs.items() if l}
    if "vote" not in logs:
        sys.exit("no vote file yet")
    dev_by_id = {a["index"]: a for a in load_dev()}
    total = len(logs["vote"])

    finished = {s: len(l) for s, l in logs.items()}
    md = ["# S7 dev: vote, vote-rank, qwen2.5:7b and qwen3:8b", "",
          "Dev alerts only (the 50 codebook alerts left out, test never opened). Pipeline v2 unchanged. One guess = first listed risk type; "
          "multi = every kept risk type. A failed form counts as a miss. Margins: 95% bootstrap (1,000 resamples, seed 0). "
          "Neighbours: the same 5 library neighbours for every system.", "",
          "Alerts finished per system: " + ", ".join(f"{s} {n} of {total}" for s, n in finished.items()) + ".", ""]
    all_four = [s for s in FILES if s in logs]
    partial = [s for s in LLMS if s in logs and len(logs[s]) < total]
    if len(all_four) < 4 or partial:
        md += ["**Not every system finished: " + (", ".join(f"{s} finished {len(logs[s])} of {total}" for s in partial) if partial else
               "missing: " + ", ".join(s for s in FILES if s not in logs)) + ". Section 1 scores all systems on the alerts every system finished; "
               "section 1b scores the finished systems on all of their own alerts.**", ""]

    sc, common = build(all_four, logs, dev_by_id)
    md += [f"## 1. Main table ({sc.n} alerts finished by every system)", "",
           table(["System", "First-guess hit [95%]", "Risk-type macro-F1 [95%]"],
                 [[s, sc.ci(sc.hit(s)), sc.ci(sc.f1(s))] for s in all_four]),
           "Multi view (everything the LLM kept; easier to hit, read as extra):", "",
           table(["System", "Multi hit [95%]", "Multi macro-F1 [95%]"],
                 [[s, sc.ci(sc.hit(f"{s} multi")), sc.ci(sc.f1(f"{s} multi"))] for s in LLMS if s in logs])]
    if partial:
        others = [s for s in all_four if s not in partial]
        sc_b, _ = build(others, logs, dev_by_id)
        md += [f"## 1b. The systems that finished, on {sc_b.n} alerts", "",
               table(["System", "First-guess hit [95%]", "Risk-type macro-F1 [95%]"], [[s, sc_b.ci(sc_b.hit(s)), sc_b.ci(sc_b.f1(s))] for s in others]), ""]

    # ---- S7 pass test -----------------------------------------------------------------------------------
    rows = []
    for s in [x for x in sc.guesses if x.split(" ")[0] in LLMS and not x.endswith("multi")]:
        row = [s]
        for base in ("vote", "voterank"):
            d, lo, hi = sc.diff(s, base)
            row += [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", verdict(lo, hi)]
        rows.append(row)
    md += ["## 2. S7 pass test (risk-type macro-F1, view All, one guess)", "",
           "Against the frozen vote this is the S7 rule: PASS only if the whole interval is above 0, otherwise TIE and the vote stays. "
           "The vote-rank column is extra information, not part of the rule.", "",
           table(["System", "minus vote", "Verdict (S7)", "minus vote-rank", "Verdict"], rows)]
    d, lo, hi = sc.diff("voterank", "vote")
    md += [f"For reference, vote-rank minus vote: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] ({verdict(lo, hi)}). "
           "Gated = the LLM may change the vote's first guess only when its first risk type has match yes with product pieces.", ""]

    # ---- by route ---------------------------------------------------------------------------------------
    route_rows = []
    for route in ("vote", "llm"):
        pos = np.array([k for k, i in enumerate(common) if logs["vote"][i]["route"] == route])
        if not len(pos):
            continue
        for s in [x for x in sc.guesses if not x.endswith("multi")]:
            route_rows.append([route, len(pos), s, f"{sc.hit(s)(pos):.3f}", f"{sc.f1(s)(pos):.3f}"])
    md += ["## 3. Split by route", "",
           table(["Route", "Alerts", "System", "First-guess hit", "Macro-F1"], route_rows),
           "Vote route = all 5 neighbours have the same risk types (the code fills the answer, no model). On that route the LLM systems equal the vote.", ""]

    # ---- reliability and cost ---------------------------------------------------------------------------
    rel = []
    for s in LLMS:
        if s not in logs:
            continue
        recs = [logs[s][i] for i in logs[s]]
        llm_recs = [r for r in recs if r["route"] == "llm"]
        count = lambda k: sum((r["repairs"] or {}).get(k, 0) for r in recs)
        fails = sum(not r["ok"] for r in recs)
        rel.append([s, len(recs), f"{fails} ({fails / len(recs):.1%})", count("retries"), count("yes_downgraded"), count("drop_undone"),
                    count("merges"), count("clue_ignored"), count("skipped"), len(llm_recs),
                    f"{statistics.mean(r['seconds'] for r in recs):.1f}",
                    f"{statistics.mean(r['seconds'] for r in llm_recs):.1f}" if llm_recs else "n/a"])
    md += ["## 4. Failures, retries, repairs, skipped, time (each model on all alerts it finished)", "",
           table(["System", "Alerts", "Failed forms", "Retries", "yes_downgraded", "drop_undone", "merges", "clue_ignored",
                  "Skipped risk types", "LLM-route alerts", "Seconds per alert (all)", "Seconds per LLM-route alert"], rel), ""]

    # ---- recall -----------------------------------------------------------------------------------------
    rec_rows = []
    for t in FOCUS:
        n_has = sum(t in tr for tr in sc.truths)
        rec_rows.append([t, n_has] + [sc.recall(s, t) for s in sc.guesses if not s.endswith("multi")])
    md += ["## 5. Fire and Environment recall (first guess is the risk type; of the alerts that truly have it)", "",
           table(["Risk type", "Alerts with it", *[s for s in sc.guesses if not s.endswith("multi")]], rec_rows), ""]

    md += ["## 6. Limits", "",
           "- Dev is scored once for this version. Nothing here may be used to tune prompt B; any change is a new decision.",
           "- Laws are a placeholder until S8 and are not scored here. Free-text invention is not checked by code (S9).",
           "- The gated variant is scored from the saved answers; it was defined before the run, not chosen from the results.", ""]

    text = "\n".join(md)
    print(text)
    if not args.no_write:
        (RUNS.parent / ("S7_dev_test.md" if args.tag else "S7_dev.md")).write_text(text)
        print("written")


if __name__ == "__main__":
    main()
