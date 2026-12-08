"""Run the analyst pipeline on dev alerts and log one JSON line per alert (resumable).

  python tools/run_analyst.py --model qwen   --set sample30
  python tools/run_analyst.py --model gemini --set all
  python tools/run_analyst.py --model qwen   --set smoke        (dev 12094, the dinosaur)
  python tools/run_analyst.py --model qwen   --set codebook50   (the 50 hand-labelled alerts)

Sets "sample30" and "all" use the dev alerts WITHOUT the 50 codebook alerts, in one fixed
random order (seed 0), so sample30 is the first 30 of "all", and any finished part of "all"
is a random sample of dev. Only the library and dev are read; the test split never is.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.analyst import build_graph, make_gemini, make_qwen  # noqa: E402
from boxes.probes import load_dev, load_library  # noqa: E402
from boxes.schemas import ProductInput  # noqa: E402

RUNS = ROOT / "reports" / "s6_runs"
CODEBOOK_CSV = ROOT / "reports" / "codebook_sample_dev50.csv"
NEIGHBOURS_JSON = RUNS / "dev_neighbours.json"
SEED = 0


class QuotaExhausted(Exception):
    """The daily free quota is used up: stop cleanly."""


def dev_neighbours(dev: list[dict], library: list[dict]) -> dict[int, list[int]]:
    """The 5 library neighbours of every dev alert: the very ones the vote uses. Saved once."""
    if NEIGHBOURS_JSON.exists():
        return {int(k): v for k, v in json.load(open(NEIGHBOURS_JSON)).items()}
    from boxes.baseline import find_neighbours
    ids = find_neighbours(dev, library)
    result = {int(a["index"]): [int(i) for i in row] for a, row in zip(dev, ids)}
    RUNS.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(NEIGHBOURS_JSON, "w"))
    return result


def codebook_ids() -> set[int]:
    return set(pd.read_csv(CODEBOOK_CSV)["index"].astype(int))


def pick_alerts(dev: list[dict], which: str, n: int | None) -> list[dict]:
    excluded = codebook_ids()
    by_id = {a["index"]: a for a in dev}
    if which == "smoke":
        return [by_id[12094]]
    if which == "codebook50":
        return [a for a in dev if a["index"] in excluded]
    pool = [a for a in dev if a["index"] not in excluded]
    random.Random(SEED).shuffle(pool)
    return pool[:30] if which == "sample30" else pool[:n] if n else pool


def retry_wait(message: str) -> float:
    """Seconds to wait after a 429, read from the error text (default 60)."""
    found = re.search(r"retry(?:Delay)?\D{0,12}(\d+(?:\.\d+)?)\s*s", message, re.IGNORECASE)
    return float(found.group(1)) + 2 if found else 60.0


def call_with_retry(graph, state, is_gemini: bool):
    """Run the graph. Wait and retry on 429 (Gemini). Stop cleanly if the daily quota is gone."""
    for attempt in range(8):
        try:
            return graph.invoke(state)
        except Exception as error:  # noqa: BLE001 - any model/network error is handled the same way
            text = str(error)
            if "429" in text or "RESOURCE_EXHAUSTED" in text:
                if re.search(r"per ?day|PerDay|daily", text, re.IGNORECASE):
                    raise QuotaExhausted(text[:300]) from error
                time.sleep(retry_wait(text))
                continue
            if attempt >= 3:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("too many retries")


def log_line(alert: dict, result: dict | None, error: str | None, seconds: float, neighbour_ids: list[int]) -> dict:
    line = {"alert_id": int(alert["index"]), "neighbour_ids": neighbour_ids, "seconds": round(seconds, 2),
            "ok": False, "assessment": None, "problems": [], "error": error, "raw": None, "tokens": None}
    if result is not None:
        raw = result["reply"].get("raw")
        usage = getattr(raw, "usage_metadata", None) or {}
        line["tokens"] = {"in": usage.get("input_tokens"), "out": usage.get("output_tokens")}
        line["problems"] = result.get("problems", [])
        if result.get("assessment") is not None:
            line["ok"] = True
            line["assessment"] = result["assessment"].model_dump()
        else:
            line["error"] = result.get("error")
            line["raw"] = str(getattr(raw, "content", raw))[:4000]
    return line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen", "gemini"], required=True)
    parser.add_argument("--set", dest="which", choices=["smoke", "sample30", "all", "codebook50"], required=True)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--tag", default="", help="name suffix for the log, e.g. lite -> gemini-lite_all.jsonl")
    parser.add_argument("--min-interval", type=float, default=0.0, help="seconds between calls (Gemini rate limit)")
    args = parser.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    name = args.model + (f"-{args.tag}" if args.tag else "")
    out = RUNS / (f"smoke_{name}.jsonl" if args.which == "smoke" else f"{name}_{args.which}.jsonl")
    if args.which == "smoke" and out.exists():
        out.unlink()

    dev, library = load_dev(), load_library()
    neighbours = dev_neighbours(dev, library)
    alerts = pick_alerts(dev, args.which, args.n)
    done = {json.loads(line)["alert_id"] for line in open(out)} if out.exists() else set()
    todo = [a for a in alerts if a["index"] not in done]
    print(f"{args.model}/{args.which}: {len(alerts)} alerts, {len(done)} already done, {len(todo)} to do", flush=True)

    graph = build_graph(make_qwen() if args.model == "qwen" else make_gemini())
    started = time.time()
    with open(out, "a") as f:
        for number, alert in enumerate(todo, 1):
            t0 = time.time()
            ids = neighbours[int(alert["index"])]
            try:
                product = ProductInput(category=alert["category"], product=alert["product"], description=alert["description"])
                result = call_with_retry(graph, {"product": product, "preset_ids": ids}, args.model == "gemini")
                line = log_line(alert, result, None, time.time() - t0, ids)
            except QuotaExhausted as quota:
                print(f"STOP: daily quota used up after {number - 1} alerts of this run. {quota}", flush=True)
                break
            except Exception as error:  # noqa: BLE001
                line = log_line(alert, None, f"call failed: {type(error).__name__}: {str(error)[:300]}", time.time() - t0, ids)
            f.write(json.dumps(line) + "\n")
            f.flush()
            print(f"[{number}/{len(todo)}] {alert['index']} ok={line['ok']} {line['seconds']}s "
                  f"problems={len(line['problems'])} {line['error'] or ''}"[:200], flush=True)
            wait = args.min_interval - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
    print(f"finished in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
