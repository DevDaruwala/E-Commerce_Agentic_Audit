"""S7 dev run: one system on all dev alerts EXCEPT the 50 codebook alerts (1,608). Resumable, one JSONL line per alert.

  python tools/run_s7_dev.py --list                      count the alerts, check neighbours, show the route split (no model)
  python tools/run_s7_dev.py --system vote               the frozen vote of the 5 neighbours (CPU)
  python tools/run_s7_dev.py --system voterank           weights 1, 1/2, 1/3, 1/4, 1/5, same tie rule (CPU)
  python tools/run_s7_dev.py --system qwen2.5            pipeline v2 with qwen2.5:7b   (GPU)
  python tools/run_s7_dev.py --system qwen3              pipeline v2 with qwen3:8b, thinking OFF (GPU)
  add  --limit 3 --tag test   to write a tiny test file (s7dev_test_<system>.jsonl) instead of the real one

Alerts: dev without the 50 in reports/codebook_sample_dev50.csv, in the fixed seed-0 shuffled order used in S6, so a
partial run is still a random sample. Neighbours: reports/s6_runs/dev_neighbours.json (the 5 library neighbours the
frozen vote uses). Same alerts and neighbours for every system. The pipeline sees category, product, description only.
The test split is never read.
"""
import argparse
import json
import logging
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.analyst import K, library_by_id  # noqa: E402
from boxes.analyst_v2 import build_graph_v2, make_qwen_v2, route_after_neighbours  # noqa: E402
from boxes.baseline import vote_guesses  # noqa: E402
from boxes.probes import load_dev, load_library  # noqa: E402
from boxes.schemas import ProductInput  # noqa: E402

RUNS = ROOT / "reports" / "s7_runs"
NEIGHBOURS_JSON = ROOT / "reports" / "s6_runs" / "dev_neighbours.json"
CODEBOOK_CSV = ROOT / "reports" / "codebook_sample_dev50.csv"
SEED = 0
RANK_WEIGHTS = [1, 1 / 2, 1 / 3, 1 / 4, 1 / 5]
SYSTEMS = {"vote": "vote", "voterank": "voterank", "qwen2.5": "qwen25", "qwen3": "qwen3"}
MODELS = {"qwen2.5": "qwen2.5:7b", "qwen3": "qwen3:8b"}


def weighted_guess(neighbour_types: list[list[str]], weights: list[float]) -> list[str]:
    """ONE guess: the risk type with the largest total weight. Ties: the closest neighbour that has a tied type, then alphabetical.

    With all weights 1 this is exactly vote_guesses (boxes/baseline.py).
    """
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


def pick_dev_alerts() -> list[dict]:
    """All dev alerts except the 50 codebook alerts, in the fixed seed-0 shuffled order."""
    excluded = set(pd.read_csv(CODEBOOK_CSV)["index"].astype(int))
    pool = [a for a in load_dev() if a["index"] not in excluded]
    random.Random(SEED).shuffle(pool)
    return pool


def read_neighbours() -> dict[int, list[int]]:
    return {int(k): [int(i) for i in v] for k, v in json.load(open(NEIGHBOURS_JSON)).items()}


def route_of(neighbour_ids: list[int]) -> str:
    library = library_by_id()
    return route_after_neighbours({"neighbours": [library[i] | {"alert_id": i} for i in neighbour_ids]})


def out_path(system: str, tag: str) -> Path:
    return RUNS / (f"s7dev_{tag}_{SYSTEMS[system]}.jsonl" if tag else f"s7dev_{SYSTEMS[system]}.jsonl")


def cpu_line(system: str, alert: dict, ids: list[int], library: list[dict], by_id: dict) -> dict:
    """The vote or the vote-rank guess (no model)."""
    started = time.time()
    if system == "vote":
        guess = vote_guesses([ids], library, "risk_types")[0]
    else:
        guess = weighted_guess([list(by_id[i]["risk_types"] or []) for i in ids], RANK_WEIGHTS)
    return {"alert_id": int(alert["index"]), "neighbour_ids": ids, "route": route_of(ids), "risk_types": guess,
            "seconds": round(time.time() - started, 4)}


def llm_line(graph, alert: dict, ids: list[int], model_name: str) -> dict:
    line = {"alert_id": int(alert["index"]), "neighbour_ids": ids, "route": route_of(ids), "model": model_name,
            "ok": False, "decided_by": "failed", "assessment": None, "repairs": None, "error": None, "seconds": None}
    started = time.time()
    try:
        product = ProductInput(category=alert["category"], product=alert["product"], description=alert["description"])
        out = graph.invoke({"product": product, "preset_ids": ids, "alert_id": int(alert["index"])})
        line["repairs"] = out.get("repairs")
        if out.get("assessment") is not None:
            line["ok"] = True
            line["assessment"] = out["assessment"].model_dump()
            line["decided_by"] = out["assessment"].decided_by
        else:
            line["error"] = out.get("error")
    except Exception as error:  # noqa: BLE001 - a model or network error is recorded as a failed alert
        line["error"] = f"call failed: {type(error).__name__}: {str(error)[:300]}"
    line["seconds"] = round(time.time() - started, 2)
    return line


def done_ids(path: Path) -> set[int]:
    return {json.loads(l)["alert_id"] for l in open(path) if l.strip()} if path.exists() else set()


def show_list(alerts: list[dict], neighbours: dict[int, list[int]]) -> None:
    missing = [a["index"] for a in alerts if len(neighbours.get(int(a["index"]), [])) != K]
    routes = Counter(route_of(neighbours[int(a["index"])]) for a in alerts)
    print(f"{len(alerts)} dev alerts (50 codebook alerts excluded), {len(missing)} without {K} neighbours")
    print(f"route split: vote {routes['vote']} ({routes['vote'] / len(alerts):.1%}), llm {routes['llm']} ({routes['llm'] / len(alerts):.1%})")
    llm = routes["llm"]
    q25, q3 = llm * 9 / 3600, llm * 30 / 3600
    print(f"expected time: qwen2.5 about {q25:.1f} h, qwen3 about {q3:.1f} h (9 s and 30 s per LLM alert, Block 4), total about {q25 + q3:.1f} h")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--system", choices=list(SYSTEMS))
    parser.add_argument("--limit", type=int, default=None, help="only the first N alerts (for a test)")
    parser.add_argument("--tag", default="", help="file tag, e.g. test")
    args = parser.parse_args()

    alerts, neighbours = pick_dev_alerts(), read_neighbours()
    if args.list or not args.system:
        show_list(alerts, neighbours)
        return
    if args.limit:
        alerts = alerts[:args.limit]

    RUNS.mkdir(parents=True, exist_ok=True)
    path = out_path(args.system, args.tag)
    done = done_ids(path)
    todo = [a for a in alerts if int(a["index"]) not in done]
    print(f"{args.system}: {len(alerts)} alerts, {len(done)} already done, {len(todo)} to do", flush=True)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    library, by_id = (load_library(), library_by_id()) if args.system in ("vote", "voterank") else (None, None)
    graph = None
    if args.system in MODELS:
        model = MODELS[args.system]
        graph = build_graph_v2(make_qwen_v2(model, thinking=False if model.startswith("qwen3") else None))
    started = time.time()
    with open(path, "a") as f:
        for number, alert in enumerate(todo, 1):
            ids = neighbours[int(alert["index"])]
            line = cpu_line(args.system, alert, ids, library, by_id) if graph is None else llm_line(graph, alert, ids, MODELS[args.system])
            f.write(json.dumps(line) + "\n")
            f.flush()
            if graph is not None or number % 200 == 0:
                print(f"[{number}/{len(todo)}] {line['alert_id']} route={line['route']} ok={line.get('ok', True)} "
                      f"{line['seconds']}s {line.get('error') or ''}"[:200], flush=True)
    print(f"finished in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
