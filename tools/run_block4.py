"""Block 4: 100 random LIBRARY alerts through the vote and pipeline v2 with qwen2.5:7b and qwen3:8b.

  python tools/run_block4.py --list                 pick the 100 (saved once), print them and the route split. No model, no truths.
  python tools/run_block4.py --system vote          the vote of the 5 neighbours (no model)
  python tools/run_block4.py --system qwen2.5       pipeline v2, qwen2.5:7b      (run it fully, then: ollama stop qwen2.5:7b)
  python tools/run_block4.py --system qwen3         pipeline v2, qwen3:8b, thinking OFF  (then: ollama stop qwen3:8b)
  GEMINI_MODEL=gemini-3.5-flash-lite python tools/run_block4.py --system gemini
                                                    pipeline v2 with Gemini on ONLY the LLM-route alerts; stops cleanly when the daily quota is gone

The 100 alerts: fixed seed 0, library only. For each alert the 5 neighbours are the closest library cards after
removing the alert itself AND every member of its twin_group. The 6 Block 3 check alerts are left out (the prompt
was tuned on them). The same neighbour ids go to all three systems. One JSONL line per alert, resumable.
The test split is never read.
"""
import argparse
import json
import logging
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.analyst import K, library_by_id  # noqa: E402
from boxes.analyst_v2 import build_graph_v2, make_gemini_v2, make_qwen_v2, route_after_neighbours  # noqa: E402
from boxes.baseline import vote_guesses  # noqa: E402
from boxes.probes import BGE, V_PLAIN, library_vectors, load_library, top_k_neighbours  # noqa: E402
from boxes.schemas import ProductInput  # noqa: E402

RUNS = ROOT / "reports" / "s7_runs"
ALERTS_JSON = RUNS / "block4_alerts.json"
SEED = 0
N = 100
CHECK_ALERTS = {3219, 2013, 12005, 10107, 5713}      # library alerts used while building prompt B (dev 12094 is not library)
SYSTEMS = {"vote": ("block4_vote.jsonl", None), "qwen2.5": ("block4_qwen25.jsonl", "qwen2.5:7b"),
           "qwen3": ("block4_qwen3.jsonl", "qwen3:8b"), "gemini": ("block4_gemini.jsonl", "gemini")}


class QuotaError(Exception):
    """A 429 from Gemini. Never recorded as a failed alert."""


def pick_alerts() -> list[dict]:
    """The 100 alerts with their 5 neighbour ids. Saved on the first call, read back after that."""
    if ALERTS_JSON.exists():
        return json.load(open(ALERTS_JSON))
    library = library_by_id()
    table, card_numbers, _ = library_vectors(V_PLAIN, BGE)
    rows = list(range(len(card_numbers)))
    random.Random(SEED).shuffle(rows)
    picked = []
    for row in rows:
        alert_id = int(card_numbers[row])
        if alert_id in CHECK_ALERTS:
            continue
        alert = library[alert_id]
        ids, _ = top_k_neighbours(table[row:row + 1], table, card_numbers, k=60)
        # Not itself and not a twin of itself (twins are near-copies: they would hand over the answer).
        neighbours = [int(i) for i in ids[0] if int(i) != alert_id and library[int(i)]["twin_group"] != alert["twin_group"]][:K]
        if len(neighbours) < K:
            continue
        picked.append({"alert_id": alert_id, "neighbour_ids": neighbours})
        if len(picked) == N:
            break
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(picked, open(ALERTS_JSON, "w"))
    return picked


def route_of(neighbour_ids: list[int]) -> str:
    library = library_by_id()
    return route_after_neighbours({"neighbours": [library[i] | {"alert_id": i} for i in neighbour_ids]})


def product_of(alert: dict) -> ProductInput:
    """The three fields the pipeline may see. Never the answer."""
    return ProductInput(category=alert["category"], product=alert["product"], description=alert["description"])


def show_list(picked: list[dict]) -> None:
    library = library_by_id()
    routes = Counter(route_of(p["neighbour_ids"]) for p in picked)
    print(f"{len(picked)} library alerts, seed {SEED}, saved in {ALERTS_JSON.relative_to(ROOT)}")
    for number, p in enumerate(picked, 1):
        a = library[p["alert_id"]]
        print(f"{number:3d}  {p['alert_id']:6d}  {route_of(p['neighbour_ids']):5s}  {a['category']} | {a['product']}")
    llm = routes["llm"]
    print(f"\nroute split: vote {routes['vote']}, llm {llm}")
    print(f"expected time: qwen2.5 about {llm * 13 / 60:.0f} min, qwen3 about {llm * 48 / 60:.0f} min (13 s and 48 s per LLM alert, Block 3)")


def vote_line(p: dict, library_all: list[dict]) -> dict:
    """The plain baseline vote (one guess) on this alert's 5 neighbours."""
    started = time.time()
    guess = vote_guesses([p["neighbour_ids"]], library_all, "risk_types")[0]
    laws = vote_guesses([p["neighbour_ids"]], library_all, "law_names")[0]
    return {"alert_id": p["alert_id"], "neighbour_ids": p["neighbour_ids"], "route": route_of(p["neighbour_ids"]),
            "risk_types": guess, "law_names": laws, "seconds": round(time.time() - started, 3)}


def llm_line(graph, p: dict) -> dict:
    alert = library_by_id()[p["alert_id"]]
    line = {"alert_id": p["alert_id"], "neighbour_ids": p["neighbour_ids"], "route": route_of(p["neighbour_ids"]),
            "ok": False, "decided_by": "failed", "assessment": None, "repairs": None, "error": None, "seconds": None}
    started = time.time()
    try:
        out = graph.invoke({"product": product_of(alert), "preset_ids": p["neighbour_ids"], "alert_id": p["alert_id"]})
        line["repairs"] = out.get("repairs")
        if out.get("assessment") is not None:
            line["ok"] = True
            line["assessment"] = out["assessment"].model_dump()
            line["decided_by"] = out["assessment"].decided_by
        else:
            line["error"] = out.get("error")
    except Exception as error:  # noqa: BLE001 - a model or network error is recorded as a failed alert
        if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
            raise QuotaError(str(error)) from error
        line["error"] = f"call failed: {type(error).__name__}: {str(error)[:300]}"
    line["seconds"] = round(time.time() - started, 2)
    return line


def retry_wait(message: str) -> float:
    """Seconds to wait after a per-minute 429, read from the error text (default 60)."""
    found = re.search(r"retry(?:Delay)?\D{0,12}(\d+(?:\.\d+)?)\s*s", message, re.IGNORECASE)
    return float(found.group(1)) + 2 if found else 60.0


def llm_line_with_quota(graph, p: dict, model_name: str) -> dict | None:
    """llm_line for Gemini. A per-minute 429 waits and retries the same alert; a daily 429 returns None (stop cleanly)."""
    for _ in range(8):
        try:
            line = llm_line(graph, p)
            line["model"] = model_name
            return line
        except QuotaError as quota:
            text = str(quota)
            if re.search(r"per ?day|PerDay|daily", text, re.IGNORECASE):
                print(f"STOP: daily quota used up. {text[:300]}", flush=True)
                return None
            time.sleep(retry_wait(text))
    print("STOP: too many 429 waits in a row", flush=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="pick the 100 and print them (no model, no truths)")
    parser.add_argument("--system", choices=list(SYSTEMS))
    parser.add_argument("--min-interval", type=float, default=0.0, help="seconds between Gemini calls")
    args = parser.parse_args()

    picked = pick_alerts()
    if args.list or not args.system:
        show_list(picked)
        return

    RUNS.mkdir(parents=True, exist_ok=True)
    filename, model = SYSTEMS[args.system]
    out_path = RUNS / filename
    done = {json.loads(line)["alert_id"] for line in open(out_path)} if out_path.exists() else set()
    todo = [p for p in picked if p["alert_id"] not in done and (args.system != "gemini" or route_of(p["neighbour_ids"]) == "llm")]
    print(f"{args.system}: {len(picked)} alerts, {len(done)} already done, {len(todo)} to do", flush=True)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if model == "gemini":
        import os
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")                      # does not override a GEMINI_MODEL set on the command line
        model_name = os.environ["GEMINI_MODEL"]
        print(f"Gemini model: {model_name}", flush=True)
        graph = build_graph_v2(make_gemini_v2())
    else:
        model_name = model
        graph = None if model is None else build_graph_v2(make_qwen_v2(model, thinking=False if model.startswith("qwen3") else None))
    library_all = load_library() if model is None else None
    started = time.time()
    with open(out_path, "a") as f:
        for number, p in enumerate(todo, 1):
            if model == "gemini":
                started_call = time.time()
                line = llm_line_with_quota(graph, p, model_name)
                if line is None:
                    break                                # quota gone: stop cleanly, nothing written for this alert
            else:
                line = vote_line(p, library_all) if model is None else llm_line(graph, p)
            f.write(json.dumps(line) + "\n")
            f.flush()
            if model == "gemini" and args.min_interval > time.time() - started_call:
                time.sleep(args.min_interval - (time.time() - started_call))
            print(f"[{number}/{len(todo)}] {line['alert_id']} route={line['route']} ok={line.get('ok', True)} {line['seconds']}s {line.get('error') or ''}"[:200], flush=True)
    print(f"finished in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
