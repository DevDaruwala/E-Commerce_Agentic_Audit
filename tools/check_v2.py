"""Block 3 check: run the v2 graph on the dinosaur (dev 12094) and on 5 LIBRARY alerts.

  python tools/check_v2.py --list   print the 6 alerts and their neighbours' risk types (no model call)
  python tools/check_v2.py --run    run the graph with local qwen2.5:7b and print each final RiskAssessmentV2
  python tools/check_v2.py --run --model qwen3:8b    the same with qwen3:8b (thinking OFF)

The 5 library alerts are picked by a fixed seed: 1 unanimous (the vote route) and 4 split.
Their own card AND every member of their twin group are removed from their neighbours. No dev run, no scoring (that is Block 4).
Only the library and dev alert 12094 are read; the test split never is.
"""
import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boxes.analyst import K, library_by_id  # noqa: E402
from boxes.analyst_v2 import build_graph_v2, make_qwen_v2, route_after_neighbours, split_pieces  # noqa: E402
from boxes.probes import BGE, V_PLAIN, library_vectors, load_dev, top_k_neighbours  # noqa: E402
from boxes.schemas import ProductInput  # noqa: E402

SEED = 0
DINO_ID = 12094
DINO_NEIGHBOURS = [2728, 6435, 11380, 1665, 123]   # the dinosaur's real library neighbours


def product_of(alert: dict) -> ProductInput:
    """The three fields the pipeline may see. Never the answer."""
    return ProductInput(category=alert["category"], product=alert["product"], description=alert["description"])


def pick_library_alerts() -> list[tuple[int, list[int]]]:
    """(library alert id, its 5 neighbour ids without itself): 1 unanimous, 2 with two groups, 2 with three or more."""
    library = library_by_id()
    table, card_numbers, _ = library_vectors(V_PLAIN, BGE)
    rows = list(range(len(card_numbers)))
    random.Random(SEED).shuffle(rows)
    chosen = {"unanimous": [], "two": [], "many": []}
    wanted = {"unanimous": 1, "two": 2, "many": 2}
    for row in rows[:600]:
        alert = library[int(card_numbers[row])]
        if len(alert["description"].split()) < 8:           # skip very thin texts
            continue
        # Look at the 60 closest cards, then drop the alert itself AND every member of its twin group
        # (twins are near-copies: they would hand the model its own answer). Keep the next 5.
        ids, _ = top_k_neighbours(table[row:row + 1], table, card_numbers, k=60)
        neighbours = [int(i) for i in ids[0] if library[int(i)]["twin_group"] != alert["twin_group"]][:K]
        if len(neighbours) < K:
            continue
        sets = {frozenset(library[i]["risk_types"] or []) for i in neighbours}
        state = {"neighbours": [library[i] | {"alert_id": i} for i in neighbours]}
        kind = "unanimous" if route_after_neighbours(state) == "vote" else ("two" if len(sets) == 2 else "many")
        if len(sets) == 1 and kind != "unanimous":
            continue                                          # unanimous but not allowed (empty / Other): skip
        if len(chosen[kind]) < wanted[kind]:
            chosen[kind].append((int(card_numbers[row]), neighbours))
        if all(len(chosen[k]) == wanted[k] for k in wanted):
            break
    return chosen["unanimous"] + chosen["two"] + chosen["many"]


def show_alert(alert_id: int, product: ProductInput, neighbour_ids: list[int], truth: list[str]) -> None:
    """Print one alert and what its neighbours say (the inspector's answer is shown for YOU, never sent to the model)."""
    library = library_by_id()
    print(f"\n=== {alert_id}: {product.category} | {product.product}")
    print(f"    Description: {product.description[:300]}")
    print(f"    Inspector's risk types (for you only): {truth}")
    for i in neighbour_ids:
        print(f"    neighbour {i}: {library[i]['risk_types']}")
    counts = Counter(t for i in neighbour_ids for t in (library[i]["risk_types"] or []))
    print(f"    votes per risk type: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="run the graph with qwen (default: only list)")
    parser.add_argument("--model", default="qwen2.5:7b", choices=["qwen2.5:7b", "qwen3:8b"], help="which local model")
    args = parser.parse_args()

    dev = {a["index"]: a for a in load_dev()}
    library = library_by_id()
    cases = [(DINO_ID, product_of(dev[DINO_ID]), DINO_NEIGHBOURS, dev[DINO_ID]["risk_types"])]
    for alert_id, neighbour_ids in pick_library_alerts():
        cases.append((alert_id, product_of(library[alert_id]), neighbour_ids, library[alert_id]["risk_types"]))

    if not args.run:
        for case in cases:
            show_alert(*case)
        return

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # qwen3 can "think" before it answers: we switch that OFF (thinking=False). qwen2.5 has no thinking mode.
    graph = build_graph_v2(make_qwen_v2(args.model, thinking=False if args.model.startswith("qwen3") else None))
    for alert_id, product, neighbour_ids, truth in cases:
        started = time.time()
        out = graph.invoke({"product": product, "preset_ids": neighbour_ids, "alert_id": alert_id})
        seconds = time.time() - started
        show_alert(alert_id, product, neighbour_ids, truth)
        print(f"    model: {args.model}   seconds: {seconds:.1f}")
        print(f"    repairs: {out['repairs']}")
        if out["assessment"] is None:
            print(f"    FAILED: {out['error']}")
        else:
            # What the LLM read first: the description pieces it marked as possible clues.
            pieces = split_pieces(product.description)
            print("    product_clues: " + (", ".join(
                f"{c.piece}={pieces[int(c.piece[1:]) - 1]!r} -> {c.risk_type}" for c in out["assessment"].product_clues)
                or "(none)"))
            print(json.dumps(out["assessment"].model_dump(), indent=2))


if __name__ == "__main__":
    main()
