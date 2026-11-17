"""Cheap improvements to the network, measured on the LIBRARY's validation part (never on dev).

1. Cap the class weights: which cap (if any) works best?
2. Learning curve: does the network get better with more training data?

Both are scored with validation_report on the validation part of the library (whole twin groups,
the same split as always). Dev is not touched here.
Run it with:  python -m boxes.improve
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boxes.classifier import make_answers
from boxes.network import make_network, make_tensors, train_network, validation_report
from boxes.probes import BGE, V_PLAIN, library_vectors, load_library

REPORTS = Path(__file__).resolve().parent.parent / "reports"
CAPS_CSV = REPORTS / "improve_weight_caps.csv"
CURVE_CSV = REPORTS / "improve_learning_curve.csv"
SEEDS = (0, 1, 2)

# The settings to compare: (name, balanced, cap). "plain" has no weights at all.
SETTINGS = [("plain", False, None), ("weights, no cap", True, None), ("weights, cap 10", True, 10.0),
            ("weights, cap 50", True, 50.0), ("weights, cap 200", True, 200.0)]


def library_data():
    """X, the two answer tables, the twin groups, and the six tensors of the split (seed 0)."""
    X, cards, _ = library_vectors(V_PLAIN, BGE)
    library = load_library()
    by_number = {alert["index"]: alert for alert in library}
    Y_danger, danger_classes = make_answers(library, "risk_types", cards)
    Y_law, law_classes = make_answers(library, "law_names", cards)
    groups = [by_number[card]["twin_group"] for card in cards]
    return make_tensors(X, Y_danger, Y_law, groups), len(danger_classes), len(law_classes)


def subsample(data: dict, fraction: float, seed: int) -> dict:
    """The same data, but only a random share of the TRAINING rows. Validation is unchanged."""
    n = len(data["X_train"])
    rows = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[: int(round(fraction * n))]
    smaller = dict(data)
    for name in ("X_train", "Y_danger_train", "Y_law_train"):
        smaller[name] = data[name][rows]
    return smaller


def score_on_validation(data, n_danger, n_law, seed, balanced=False, max_weight=None) -> dict:
    """Train one network and score it on the library's validation part."""
    network = make_network(768, n_danger, n_law, seed=seed)
    network, history = train_network(network, data, balanced=balanced, seed=seed, max_weight=max_weight)
    report = validation_report(network, data["X_val"], data["Y_danger_val"], data["Y_law_val"])
    return {**report, "epochs": len(history)}


def run_weight_caps(data, n_danger, n_law) -> pd.DataFrame:
    """Every setting, 3 seeds each. The winner is the best mean of (danger macro-F1 + law macro-F1) / 2."""
    rows = []
    for name, balanced, cap in SETTINGS:
        for seed in SEEDS:
            rows.append({"setting": name, "cap": cap if cap is not None else np.nan, "balanced": balanced, "seed": seed,
                         **score_on_validation(data, n_danger, n_law, seed, balanced, cap)})
    result = pd.DataFrame(rows)
    result["macro_f1_mean_of_both"] = (result["danger_macro_f1"] + result["law_macro_f1"]) / 2
    result.round(4).to_csv(CAPS_CSV, index=False)
    return result


def run_learning_curve(data, n_danger, n_law) -> pd.DataFrame:
    """The plain network trained on 25%, 50%, 75% and 100% of the training rows, 3 seeds each."""
    rows = []
    for fraction in (0.25, 0.5, 0.75, 1.0):
        for seed in SEEDS:
            smaller = subsample(data, fraction, seed)
            rows.append({"fraction": fraction, "training_rows": len(smaller["X_train"]), "seed": seed,
                         **score_on_validation(smaller, n_danger, n_law, seed)})
    result = pd.DataFrame(rows)
    result.round(4).to_csv(CURVE_CSV, index=False)
    return result


def best_cap_setting() -> tuple[str, bool, float | None]:
    """Read the saved weight-cap results and give back the winning setting (name, balanced, cap)."""
    table = pd.read_csv(CAPS_CSV)
    mean = table.groupby("setting")["macro_f1_mean_of_both"].mean()
    winner = mean.idxmax()
    for name, balanced, cap in SETTINGS:
        if name == winner:
            return name, balanced, cap
    raise KeyError(winner)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    data, n_danger, n_law = library_data()
    print("1. Weight caps, on the library's validation part (mean of 3 seeds):")
    caps = run_weight_caps(data, n_danger, n_law)
    columns = ["danger_hit_rate", "danger_macro_f1", "law_hit_rate", "law_macro_f1", "macro_f1_mean_of_both", "epochs"]
    print(caps.groupby("setting", sort=False)[columns].mean().round(4).to_string())
    print("winner:", best_cap_setting())
    print("\n2. Learning curve (plain network), on the library's validation part (mean of 3 seeds):")
    curve = run_learning_curve(data, n_danger, n_law)
    print(curve.groupby(["fraction", "training_rows"])[columns[:4]].mean().round(4).to_string())
    print(f"\nsaved to {CAPS_CSV} and {CURVE_CSV}")
