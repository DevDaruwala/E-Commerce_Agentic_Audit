"""Screen many network improvements on the LIBRARY's validation part (dev is never read here).

Every idea trains the network with 5 seeds and is scored on the validation part (whole twin groups,
the same split as always) by the mean of the danger and law macro-F1. The baseline is the plain
S5 network. An idea only "beats the noise" if its mean gain is bigger than the baseline's spread across
seeds AND its own spread.

A warning that stays true: we pick the best of ~30 ideas on 2,392 validation alerts, so the winner
is a little lucky ("winner's curse"). That is why the final candidates are confirmed on dev ONCE,
with margins of error, and why we combine only the ideas that beat the noise.

Run it with:  python -m boxes.improve_network
"""
from pathlib import Path

import numpy as np
import pandas as pd

from boxes.classifier import make_answers
from boxes.network import make_network, make_tensors, train_network, validation_report
from boxes.probes import BGE, V_PLAIN, library_vectors, load_library
from boxes.text_fields import load_variant

REPORTS = Path(__file__).resolve().parent.parent / "reports"
SCREEN_CSV = REPORTS / "improve_screen.csv"
SEEDS = (0, 1, 2, 3, 4)


def baseline_variant() -> dict:
    return {"name": "baseline", "group": "baseline", "x": "plain", "net": {}, "train": {}}


def all_variants() -> list[dict]:
    """The ideas to screen. net = make_network options, train = train_network options, x = which numbers."""
    v = [baseline_variant()]
    add = lambda name, group, net=None, train=None, x="plain": v.append(
        {"name": name, "group": group, "x": x, "net": net or {}, "train": train or {}})
    # Input
    add("text + name", "input", x="with_name")
    add("text + name + brand + origin", "input", x="with_details")
    add("numbers + category one-hot", "input", x="plain+category")
    # Network shape
    for hidden in (128, 512, 1024):
        add(f"hidden {hidden}", "network", net={"hidden": hidden})
    for dropout in (0.1, 0.4, 0.6):
        add(f"dropout {dropout}", "network", net={"dropout": dropout})
    add("layer norm", "network", net={"norm": True})
    add("2 hidden layers", "network", net={"n_hidden_layers": 2})
    add("2 hidden layers + norm", "network", net={"n_hidden_layers": 2, "norm": True})
    # Training
    for lr in (3e-4, 3e-3):
        add(f"learning rate {lr}", "training", train={"learning_rate": lr})
    for wd in (0.01, 0.1):
        add(f"weight decay {wd}", "training", train={"weight_decay": wd})
    for batch in (64, 256):
        add(f"batch {batch}", "training", train={"batch_size": batch})
    add("stop on macro-F1", "training", train={"stop_on": "macro_f1"})
    # Loss and imbalance
    add("weights cap 10 (S5 follow-up)", "imbalance", train={"balanced": True, "max_weight": 10.0})
    add("weights sqrt", "imbalance", train={"balanced": True, "weight_power": 0.5})
    add("weights sqrt, cap 10", "imbalance", train={"balanced": True, "weight_power": 0.5, "max_weight": 10.0})
    add("focal loss gamma 1", "imbalance", train={"loss": "focal", "focal_gamma": 1.0})
    add("focal loss gamma 2", "imbalance", train={"loss": "focal", "focal_gamma": 2.0})
    add("oversample rare 0.25", "imbalance", train={"sampler_power": 0.25})
    add("oversample rare 0.5", "imbalance", train={"sampler_power": 0.5})
    add("head weights danger 1, law 0.5", "imbalance", train={"head_weights": (1.0, 0.5)})
    add("head weights danger 0.5, law 1", "imbalance", train={"head_weights": (0.5, 1.0)})
    # Added after the first screening: oversampling won, so follow the trend and try combinations with it.
    over = {"sampler_power": 0.5}
    add("oversample rare 0.75", "oversampling", train={"sampler_power": 0.75})
    add("oversample rare 1.0", "oversampling", train={"sampler_power": 1.0})
    add("oversample 0.5 + weights sqrt", "combo", train={**over, "balanced": True, "weight_power": 0.5})
    add("oversample 0.5 + batch 64", "combo", train={**over, "batch_size": 64})
    add("oversample 0.5 + hidden 1024", "combo", net={"hidden": 1024}, train=over)
    add("oversample 0.5 + layer norm", "combo", net={"norm": True}, train=over)
    add("oversample 0.5 + category one-hot", "combo", train=over, x="plain+category")
    add("oversample 0.5 + stop on macro-F1", "combo", train={**over, "stop_on": "macro_f1"})
    return v


def load_inputs(library: list[dict]) -> dict[str, np.ndarray]:
    """The library numbers of every input version, in library order."""
    plain, cards, _ = library_vectors(V_PLAIN, BGE)
    assert cards == [a["index"] for a in library], "the frozen numbers are not in library order"
    categories = sorted({a["category"] for a in library})
    one_hot = np.array([[1.0 if a["category"] == c else 0.0 for c in categories] for a in library], dtype=np.float32)
    return {"plain": plain, "with_name": load_variant("with_name")[0], "with_details": load_variant("with_details")[0],
            "plain+category": np.concatenate([plain, one_hot], axis=1)}


def data_for(X: np.ndarray, library: list[dict]):
    """The six tensors (same split as always) for these input numbers, plus the head sizes."""
    cards = [a["index"] for a in library]
    Y_danger, danger_classes = make_answers(library, "risk_types", cards)
    Y_law, law_classes = make_answers(library, "law_names", cards)
    data = make_tensors(X, Y_danger, Y_law, [a["twin_group"] for a in library])
    return data, len(danger_classes), len(law_classes)


def screen(variants: list[dict], seeds=SEEDS) -> pd.DataFrame:
    """Train every variant with every seed and score it on the validation part. One row per run."""
    library = load_library()
    inputs = load_inputs(library)
    prepared = {name: data_for(X, library) for name, X in inputs.items()}
    rows = []
    for variant in variants:
        data, n_danger, n_law = prepared[variant["x"]]
        for seed in seeds:
            network = make_network(data["X_train"].shape[1], n_danger, n_law, seed=seed, **variant["net"])
            network, history = train_network(network, data, seed=seed, **variant["train"])
            report = validation_report(network, data["X_val"], data["Y_danger_val"], data["Y_law_val"])
            rows.append({"name": variant["name"], "group": variant["group"], "seed": seed, "epochs": len(history), **report})
        done = pd.DataFrame(rows).query("name == @variant['name']")
        print(f"{variant['name']:34} both-F1 {((done.danger_macro_f1 + done.law_macro_f1) / 2).mean():.4f}", flush=True)
    result = pd.DataFrame(rows)
    result["both_f1"] = (result["danger_macro_f1"] + result["law_macro_f1"]) / 2
    result.round(4).to_csv(SCREEN_CSV, index=False)
    return result


def summarise(result: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds for each idea, the gain over the baseline, and whether it beats the baseline's noise."""
    grouped = result.groupby(["group", "name"], sort=False)
    table = grouped.agg(danger_hit=("danger_hit_rate", "mean"), danger_f1=("danger_macro_f1", "mean"),
                        law_hit=("law_hit_rate", "mean"), law_f1=("law_macro_f1", "mean"),
                        both_f1=("both_f1", "mean"), seed_spread=("both_f1", "std"), epochs=("epochs", "mean")).reset_index()
    base = table.loc[table["name"] == "baseline"].iloc[0]
    noise = base["seed_spread"]
    table["gain"] = table["both_f1"] - base["both_f1"]
    # An idea beats the noise only if its gain is bigger than the baseline's seed spread AND its own.
    table["beats_noise"] = table["gain"] > np.maximum(noise, table["seed_spread"].fillna(0))
    return table.sort_values("gain", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    old = pd.read_csv(SCREEN_CSV) if SCREEN_CSV.exists() else pd.DataFrame()
    todo = [v for v in all_variants() if v["name"] not in set(old.get("name", []))]
    print(f"{len(old.get('name', pd.Series(dtype=str)).unique())} ideas already screened; {len(todo)} to run")
    new = screen(todo) if todo else pd.DataFrame()
    screened = pd.concat([old, new], ignore_index=True)
    screened.round(4).to_csv(SCREEN_CSV, index=False)
    summary = summarise(screened)
    print("\nScreening on the library's validation part (mean of 5 seeds; gain = both-F1 minus the baseline):")
    print(summary.round(4).to_string(index=False))
    print(f"\nthe baseline's own seed spread (the noise): {summary.loc[summary['name'] == 'baseline', 'seed_spread'].iloc[0]:.4f}")
    summary.round(4).to_csv(REPORTS / "improve_screen_summary.csv", index=False)
