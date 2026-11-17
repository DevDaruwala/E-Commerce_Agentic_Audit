"""How much does the network's score change with the random seed? (S5)

A network starts from random weights and sees the batches in a random order, so two runs with
different seeds give slightly different networks. One run can be lucky or unlucky. Here we train
each setting with 5 seeds (0 to 4) and score each one with the same scorecard on dev.

This is NOT a search for the best seed. The table in reports/baseline_table.csv uses seed 0 only,
and we report the spread (and the mean), never the best of the five.

Only the library is used for training and early stopping. Dev is only used for scoring.
Run it with:  python -m boxes.network_runs
"""
from pathlib import Path

import pandas as pd

from boxes.baseline import network_guesses
from boxes.probes import BGE, V_PLAIN, embed_dev_queries, library_vectors, load_dev, load_library
from boxes.scorecard import scorecard

SEEDS = (0, 1, 2, 3, 4)
SEEDS_CSV = Path(__file__).resolve().parent.parent / "reports" / "network_seeds.csv"


def run_seeds(seeds=SEEDS) -> pd.DataFrame:
    """Train and score both settings for every seed. Out: one row per seed, setting and view."""
    library, dev = load_library(), load_dev()
    X, card_numbers, _ = library_vectors(V_PLAIN, BGE)
    X_dev, _ = embed_dev_queries(dev, BGE)

    tables = []
    for balanced in (False, True):
        for seed in seeds:
            guesses, history = network_guesses(library, X, card_numbers, X_dev, balanced, seed=seed)
            table = scorecard(dev, guesses["risk_types"], guesses["law_names"])
            table.insert(0, "epochs", len(history))
            table.insert(0, "seed", seed)
            table.insert(0, "setting", "network balanced" if balanced else "network plain")
            tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result.round(4).to_csv(SEEDS_CSV, index=False)
    return result


def summarise(result: pd.DataFrame) -> pd.DataFrame:
    """Mean, smallest and largest score over the seeds, for each setting and view."""
    scores = ["danger_hit_rate", "danger_macro_f1", "law_hit_rate", "law_macro_f1"]
    summary = result.groupby(["setting", "view"], sort=False)[scores].agg(["mean", "min", "max"])
    return summary


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    seeds_result = run_seeds()
    print(seeds_result.groupby("setting")["epochs"].agg(["min", "max"]).rename(columns={"min": "fewest epochs", "max": "most epochs"}))
    print(summarise(seeds_result).round(4).to_string())
    print(f"\nsaved to {SEEDS_CSV}")
