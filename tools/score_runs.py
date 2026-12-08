"""Score the analyst runs against the vote and write reports/S6_model_comparison.md.

  python tools/score_runs.py [--gemini-name gemini-3.5-flash]

Uses the existing scorecard and compare_methods (no new formulas). Safe to run while the
runs are still going: it scores whatever is finished. The test split is never read.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.baseline import LABELS, compare_methods, vote_guesses  # noqa: E402
from boxes.probes import load_dev, load_library  # noqa: E402
from boxes.scorecard import is_right, scorecard  # noqa: E402

RUNS = ROOT / "reports" / "s6_runs"
OUT = ROOT / "reports" / "S6_model_comparison.md"
LABEL_OF = {"risk_types": "danger", "law_names": "law"}   # the names scorecard/compare_methods use


def read_log(path: Path) -> dict[int, dict]:
    """One record per alert (the last line wins)."""
    if not path.exists():
        return {}
    records = {}
    for line in open(path):
        if line.strip():
            record = json.loads(line)
            records[record["alert_id"]] = record
    return records


def model_guesses(record: dict, multi: bool) -> dict[str, list[str]]:
    """One alert's guesses. A failure or 'not enough information' is an empty guess = a miss."""
    claims = (record.get("assessment") or {}).get("dangers", []) if record.get("ok") else []
    types = [c["danger"] for c in claims]
    laws = list(dict.fromkeys(law for c in claims for law in c["laws"]))
    if not multi:
        types, laws = types[:1], laws[:1]
    return {"risk_types": types, "law_names": laws}


def fmt(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def table_md(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(frame.columns) + " |\n|" + "---|" * len(frame.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in frame.values) + "\n"


def evaluate(records: dict[int, dict], dev_by_id: dict, vote_all: dict, multi: bool):
    """Score one model and the vote on the SAME alerts. Returns (alerts, vote, model, scorecards, compare)."""
    ids = [i for i in dev_by_id if i in records]
    alerts = [dev_by_id[i] for i in ids]
    vote = {label: [vote_all[label][i] for i in ids] for label in LABELS}
    model = {label: [model_guesses(records[i], multi)[label] for i in ids] for label in LABELS}
    cards = {"vote": scorecard(alerts, vote["risk_types"], vote["law_names"]),
             "model": scorecard(alerts, model["risk_types"], model["law_names"])}
    compare = compare_methods(alerts, vote, model) if len(alerts) >= 20 else None
    return alerts, vote, model, cards, compare


def row_of(card: pd.DataFrame, view: str = "All") -> pd.Series:
    return card[card["view"] == view].iloc[0]


def pass_test(compare: pd.DataFrame | None) -> str:
    if compare is None:
        return "not enough alerts finished"
    row = compare[(compare.label == "danger") & (compare.view == "All") & (compare.measure == "macro-F1")].iloc[0]
    verdict = {"better": "PASS (model wins)", "worse": "FAIL (model is worse)", "tie": "TIE (keep the vote)"}[row.verdict]
    return f"{verdict}: difference {row.difference:+.3f}, 95% interval [{row.low:+.3f}, {row.high:+.3f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemini-name", default="gemini-3.5-flash")
    args = parser.parse_args()
    names = {"qwen": "qwen2.5:7b (local)", "gemini": f"{args.gemini_name}", "gemini-lite": "gemini-3.5-flash-lite"}

    dev, library = load_dev(), load_library()
    dev_by_id = {a["index"]: a for a in dev}
    neighbours = {int(k): v for k, v in json.load(open(RUNS / "dev_neighbours.json")).items()}
    order = [a["index"] for a in dev]
    vote_lists = {label: vote_guesses([neighbours[i] for i in order], library, label) for label in LABELS}
    vote_all = {label: dict(zip(order, vote_lists[label])) for label in LABELS}

    logs = {m: read_log(RUNS / f"{m}_all.jsonl") for m in names}
    md = ["# S6: qwen and Gemini against the vote (dev)", "",
          "Plain-language summary of one overnight run. Scored on **dev** only (the 50 codebook alerts left out; "
          "test never opened). Every model answer is turned into guesses and marked by the same `scorecard` and "
          "`compare_methods` as the vote. 'Risk type' is what the code calls 'danger'.", "",
          f"- Local model: qwen2.5:7b through Ollama, temperature 0, 8,192-token window, on the laptop GPU.",
          "- Gemini, two models (the model in `.env`, gemini-2.5-flash, is no longer available to new keys, so `.env` was not "
          "changed and the model name was passed for the run instead): "
          f"`{args.gemini_name}` is the stronger one, but the FREE tier allows only 20 requests per day per model, so it finished "
          "just the 17 alerts of the 30-alert trial (section 5) before the quota ran out. "
          "`gemini-3.5-flash-lite` has a larger quota and is the Gemini that was run on dev. Temperature 0 was requested; "
          "the library warned that these models may ignore it. The two Gemini models are never mixed in one row.",
          "- Alerts were run in one fixed random order, so a model that did not finish still has a fair random sample.",
          "- A failed or empty answer counts as a miss. 'One guess' = the first listed risk type and the first listed law. "
          "'Multi' = everything the model listed (easier to hit, so read it as extra information).", ""]

    # ---- main table -------------------------------------------------------------------------
    rows, details, passes = [], [], []
    evals = {}
    for m, records in logs.items():
        if not records:
            continue
        for multi in (False, True):
            alerts, vote, model, cards, compare = evaluate(records, dev_by_id, vote_all, multi)
            evals[(m, multi)] = (alerts, vote, model, cards, compare)
    md += ["## 1. Scores (view: All alerts)", ""]
    for m in names:
        if (m, False) not in evals:
            md += [f"**{names[m]}**: no finished alerts.", ""]
            continue
        alerts, _, _, cards, compare = evals[(m, False)]
        v, one = row_of(cards["vote"]), row_of(cards["model"])
        multi_row = row_of(evals[(m, True)][3]["model"])
        frame = pd.DataFrame([
            ["Vote (5 neighbours)", len(alerts), fmt(v.danger_hit_rate), fmt(v.danger_macro_f1), fmt(v.law_hit_rate), fmt(v.law_macro_f1)],
            [f"{names[m]}, one guess", len(alerts), fmt(one.danger_hit_rate), fmt(one.danger_macro_f1), fmt(one.law_hit_rate), fmt(one.law_macro_f1)],
            [f"{names[m]}, multi", len(alerts), fmt(multi_row.danger_hit_rate), fmt(multi_row.danger_macro_f1), fmt(multi_row.law_hit_rate), fmt(multi_row.law_macro_f1)],
        ], columns=["System (same alerts)", "Alerts", "Risk type hit", "Risk type macro-F1", "Law hit", "Law macro-F1"])
        md += [f"**{names[m]}**: {len(alerts)} alerts finished (the vote is re-scored on exactly these)", "", table_md(frame)]

    # ---- differences with margins -------------------------------------------------------------
    md += ["## 2. Model minus vote, with 95% margin of error (one guess)", "",
           "Better / worse only when the interval does not cross 0 (paired bootstrap, 1,000 resamples, seed 0).", ""]
    for m in names:
        if (m, False) not in evals or evals[(m, False)][4] is None:
            continue
        compare = evals[(m, False)][4]
        show = compare[compare.view.isin(["All", "Without copies"])].copy()
        show["what"] = show.label.map({"danger": "risk type", "law": "law"}) + " " + show.measure
        frame = pd.DataFrame({"View": show.view, "Measure": show.what, "Vote": show.vote.map(fmt), "Model": show.classifier.map(fmt),
                              "Difference": show.difference.map(lambda x: f"{x:+.3f}"),
                              "95% interval": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(show.low, show.high)],
                              "Verdict": show.verdict})
        md += [f"**{names[m]}**", "", table_md(frame)]
        passes.append((m, pass_test(compare), pass_test(evals[(m, True)][4])))

    md += ["## 3. S7 pass test", "",
           "Written before any score: a model wins only if the whole 95% interval of (model risk type macro-F1 minus vote risk type "
           "macro-F1) on dev, view All, is above 0. Otherwise it is a tie and we keep the vote.", ""]
    for m, one, multi in passes:
        md += [f"- **{names[m]}**, one guess: {one}", f"- **{names[m]}**, multi: {multi}"]
    if not passes:
        md += ["- no model has enough finished alerts yet"]
    md += ["", "Caution: a model that did not finish dev is scored on a random sample of dev (see 'Alerts finished' in section 1). "
           "A PASS on a partial run has to be confirmed on all of dev before S7 relies on it."]
    md += [""]

    # ---- reliability and cost -----------------------------------------------------------------
    stats = []
    for m, records in logs.items():
        if not records:
            continue
        recs = list(records.values())
        secs = [r["seconds"] for r in recs]
        tok_in = [r["tokens"]["in"] for r in recs if r.get("tokens") and r["tokens"].get("in")]
        tok_out = [r["tokens"]["out"] for r in recs if r.get("tokens") and r["tokens"].get("out")]
        n = len(recs)
        stats.append([names[m], n, f"{sum(not r['ok'] for r in recs) / n:.1%}",
                      f"{sum(r['ok'] and r['assessment']['status'] == 'not_enough_information' for r in recs) / n:.1%}",
                      f"{sum(bool(r['problems']) for r in recs) / n:.1%}",
                      f"{statistics.mean(secs):.1f} / {statistics.median(secs):.1f}",
                      f"{statistics.mean(tok_in):.0f} / {statistics.mean(tok_out):.0f}" if tok_in and tok_out else "n/a"])
    md += ["## 4. Failures, time and size", "",
           table_md(pd.DataFrame(stats, columns=["Model", "Alerts finished", "Failed (no valid answer)", "'Not enough information'",
                                                 "Quote or id check failed", "Seconds per alert (mean / median)", "Tokens in / out (mean)"])) if stats else "Nothing finished yet.\n",
           "Seconds include waiting and retries (for Gemini, 429 waits). 'Failed' means the reply did not pass the RiskAssessment form or the call errored; "
           "the raw reply is kept in the log. 'Check failed' = a quote not in the description or a neighbour id that was not given.", ""]

    # ---- 30-alert comparison of both models ------------------------------------------------------
    s30 = {m: read_log(RUNS / f"{m}_sample30.jsonl") for m in names}
    s30 = {m: r for m, r in s30.items() if r}
    if len(s30) >= 2:
        common = [i for i in s30["qwen"] if all(i in r for r in s30.values())] if "qwen" in s30 else []
        if common:
            sub = {m: {i: s30[m][i] for i in common} for m in s30}
            ordered = [dev_by_id[i] for i in common]
            v = {label: [vote_all[label][i] for i in common] for label in LABELS}
            parts = [["Vote", *[fmt(x) for x in row_of(scorecard(ordered, v["risk_types"], v["law_names"])).iloc[2:6]]]]
            for m in s30:
                g = {label: [model_guesses(sub[m][i], False)[label] for i in common] for label in LABELS}
                parts.append([names[m], *[fmt(x) for x in row_of(scorecard(ordered, g["risk_types"], g["law_names"])).iloc[2:6]]])
            md += [f"## 5. The small trial (the same {len(common)} random dev alerts for every model shown, one guess)", "",
                   table_md(pd.DataFrame(parts, columns=["System", "Risk type hit", "Risk type macro-F1", "Law hit", "Law macro-F1"])),
                   "Too few alerts for any verdict; this was a check that the pipeline works.", ""]

    # ---- examples -------------------------------------------------------------------------------
    for m in ("gemini-lite", "qwen"):
        if (m, False) in evals and len(evals[(m, False)][0]) >= 20:
            alerts, vote, model, _, _ = evals[(m, False)]
            wins = [k for k, a in enumerate(alerts) if is_right(model["risk_types"][k], a["risk_types"]) and not is_right(vote["risk_types"][k], a["risk_types"])]
            loses = [k for k, a in enumerate(alerts) if not is_right(model["risk_types"][k], a["risk_types"]) and is_right(vote["risk_types"][k], a["risk_types"])]
            rng = random.Random(0)
            picks = [("beat", k) for k in rng.sample(wins, min(3, len(wins)))] + [("lost to", k) for k in rng.sample(loses, min(2, len(loses)))]
            md += [f"## 6. Five examples ({names[m]} against the vote, risk type)", "",
                   f"On the finished alerts the model beat the vote on {len(wins)} and lost to it on {len(loses)}.", ""]
            for outcome, k in picks:
                a = alerts[k]
                desc = " ".join(a["description"].split())
                md += [f"- **Model {outcome} the vote**, alert {a['index']}: {a['product']}. \"{desc[:160]}\" True: {', '.join(a['risk_types'])}. "
                       f"Vote said {', '.join(vote['risk_types'][k]) or 'nothing'}; model said {', '.join(model['risk_types'][k]) or 'nothing'}."]
            md += [""]
            break

    # ---- clue groups on the 50 codebook alerts -----------------------------------------------------
    csv = pd.read_csv(RUNS.parent / "codebook_sample_dev50.csv")
    clue = dict(zip(csv["index"].astype(int), csv["clue_in_description"]))
    c50 = {m: read_log(RUNS / f"{m}_codebook50.jsonl") for m in names}
    if any(c50.values()):
        parts = []
        for group in ("yes", "partly", "no"):
            ids = [i for i in clue if clue[i] == group]
            row = [group, len(ids)]
            def hit(guesses, keep):
                kept = [(g, i) for g, i in zip(guesses, keep)]
                return "n/a" if not kept else f"{sum(is_right(g, dev_by_id[i]['risk_types']) for g, i in kept) / len(kept):.2f} (n={len(kept)})"
            row.append(hit([vote_all["risk_types"][i] for i in ids], ids))
            for m in names:
                done_ids = [i for i in ids if i in c50[m]]
                row.append(hit([model_guesses(c50[m][i], False)["risk_types"] for i in done_ids], done_ids) if done_ids else "n/a")
            parts.append(row)
        md += ["## 7. Clue in the description (your hand labels, the 50 codebook alerts only)", "",
               "Your labels exist only for the 50 alerts that the codebook was written from, so they are left out of every score above. "
               "This table is a side look and is **optimistic**: the rules were written while reading these alerts. Risk type hit rate, one guess, over the alerts each model finished (n). Gemini models did not finish all 50 (daily quota).", "",
               table_md(pd.DataFrame(parts, columns=["Clue in description", "Alerts", "Vote", *[names[m] for m in names]])), ""]
    if ("qwen", False) in evals or ("gemini", False) in evals:
        any_alerts = (evals.get(("gemini", False)) or evals[("qwen", False)])[0]
        copies = sum(bool(a["same_words_in_library"]) for a in any_alerts)
        md += [f"Near-copies (same words as a library alert): {copies} of {len(any_alerts)} scored alerts. "
               "Section 2 shows the 'Without copies' view next to 'All'.", ""]

    OUT.write_text("\n".join(md))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
