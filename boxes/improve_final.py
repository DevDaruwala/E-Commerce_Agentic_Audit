"""The final stage of the network improvements.

1. Combine the ideas that beat the noise in boxes/improve_network.py (the best one of each group),
   and check the combination on the LIBRARY's validation part, against the best single idea.
2. With the winning setting, train 5 networks (seeds 0 to 4) and, on the validation part only,
   choose the ensemble, the logit adjustment tau and the vote blend alpha for each head.
3. Score at most 3 candidates on dev, ONCE each, with margins of error against the vote, the
   weighted regression and the original network:
     A. the winning setting, one network (seed 0)
     B. the 5-network ensemble with the chosen logit adjustment
     C. B blended with the vote
Dev is not used for any choice. The test split is never read. The originals are fingerprinted.

Run it with:  python -m boxes.improve_final
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boxes.baseline import VOTE, collect_guesses, compare_methods
from boxes.classifier import make_answers
from boxes.combine import adjust_scores, blend, choose_for_head, ensemble_scores, head_score, type_prior, vote_shares
from boxes.improve_network import SEEDS, all_variants, baseline_variant, data_for, load_inputs, summarise
from boxes.network import make_network, train_network, validation_report
from boxes.probes import BGE, embed_dev_queries, load_dev, load_library
from boxes.scorecard import scorecard
from boxes.text_fields import load_variant
from boxes.undersample import fingerprint, originals_to_protect

REPORTS = Path(__file__).resolve().parent.parent / "reports"
GROUPS = ("input", "network", "training", "imbalance")


def combine_winners(summary: pd.DataFrame) -> dict:
    """One combined setting: the best idea of each group that beats the noise (the groups are compatible)."""
    by_name = {v["name"]: v for v in all_variants()}
    combined = {"name": "combined", "group": "combined", "x": "plain", "net": {}, "train": {}}
    chosen = []
    for group in GROUPS:
        winners = summary[(summary["group"] == group) & (summary["beats_noise"])]
        if len(winners) == 0:
            continue
        best = by_name[winners.sort_values("gain", ascending=False).iloc[0]["name"]]
        combined["x"] = best["x"] if group == "input" else combined["x"]
        combined["net"].update(best["net"])
        combined["train"].update(best["train"])
        chosen.append(best["name"])
    combined["chosen"] = chosen
    return combined


def evaluate(variant: dict, library: list[dict], inputs: dict, seeds=SEEDS) -> pd.DataFrame:
    """Train a variant with every seed and score it on the validation part."""
    data, n_danger, n_law = data_for(inputs[variant["x"]], library)
    rows = []
    for seed in seeds:
        network = make_network(data["X_train"].shape[1], n_danger, n_law, seed=seed, **variant["net"])
        network, history = train_network(network, data, seed=seed, **variant["train"])
        report = validation_report(network, data["X_val"], data["Y_danger_val"], data["Y_law_val"])
        rows.append({"name": variant["name"], "seed": seed, "epochs": len(history), **report})
    result = pd.DataFrame(rows)
    result["both_f1"] = (result["danger_macro_f1"] + result["law_macro_f1"]) / 2
    return result


def train_networks(variant: dict, library: list[dict], inputs: dict, seeds=SEEDS):
    """Train one network per seed. Out: (list of networks, the data tensors, n_danger, n_law)."""
    data, n_danger, n_law = data_for(inputs[variant["x"]], library)
    networks = []
    for seed in seeds:
        network = make_network(data["X_train"].shape[1], n_danger, n_law, seed=seed, **variant["net"])
        network, _ = train_network(network, data, seed=seed, **variant["train"])
        networks.append(network)
    return networks, data, n_danger, n_law


def dev_inputs(name: str, dev: list[dict], library: list[dict]) -> np.ndarray:
    """The dev numbers of an input version, in dev order."""
    if name == "plain":
        return embed_dev_queries(dev, BGE)[0]
    if name == "plain+category":
        categories = sorted({a["category"] for a in library})
        one_hot = np.array([[1.0 if a["category"] == c else 0.0 for c in categories] for a in dev], dtype=np.float32)
        return np.concatenate([embed_dev_queries(dev, BGE)[0], one_hot], axis=1)
    return load_variant(name)[1]


def run() -> dict:
    protected = originals_to_protect()
    before = fingerprint(protected)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 200)

    library, dev = load_library(), load_dev()
    inputs = load_inputs(library)

    # ---- 1. Combine the winners and compare on the validation part.
    summary = summarise(pd.read_csv(REPORTS / "improve_screen.csv"))
    noise = summary.loc[summary["name"] == "baseline", "seed_spread"].iloc[0]
    best_single = all_variants()[0] if summary.iloc[0]["name"] == "baseline" else {
        v["name"]: v for v in all_variants()}[summary.iloc[0]["name"]]
    combined = combine_winners(summary)
    print("ideas that beat the noise:", summary[summary["beats_noise"]]["name"].tolist(), "| noise", round(noise, 4))
    print("combined from:", combined["chosen"])

    by_name = {v["name"]: v for v in all_variants()}
    candidates = {"baseline": baseline_variant(), "oversampling alone": by_name["oversample rare 0.5"],
                  "best single": best_single}
    if combined["chosen"]:
        candidates["combined"] = combined
    comparison = []
    for label, variant in candidates.items():
        result = evaluate(variant, library, inputs)
        comparison.append({"candidate": label, "idea": variant["name"], "both_f1": result["both_f1"].mean(),
                           "spread": result["both_f1"].std(), "danger_f1": result["danger_macro_f1"].mean(),
                           "law_f1": result["law_macro_f1"].mean(), "danger_hit": result["danger_hit_rate"].mean(),
                           "law_hit": result["law_hit_rate"].mean()})
    comparison = pd.DataFrame(comparison)
    comparison.round(4).to_csv(REPORTS / "improve_final_validation.csv", index=False)
    print("\nOn the library's validation part (5 seeds):")
    print(comparison.round(4).to_string(index=False))
    # The winner: among the candidates within one seed spread of the best, the SIMPLEST one
    # (fewest changes). This keeps us from picking a lucky extra idea out of many.
    best_row = comparison.sort_values("both_f1", ascending=False).iloc[0]
    close = comparison[comparison["both_f1"] >= best_row["both_f1"] - best_row["spread"]]
    complexity = lambda v: len(v["net"]) + len(v["train"]) + (v["x"] != "plain")
    winner_label = min(close["candidate"], key=lambda name: complexity(candidates[name]))
    final = candidates[winner_label]
    print("\nwinning setting:", winner_label, "->", final["name"], final["x"], final["net"], final["train"])

    # ---- 2. Five networks of the winning setting; tau and alpha on the validation part.
    networks, data, n_danger, n_law = train_networks(final, library, inputs)
    val_d, val_l = ensemble_scores(networks, data["X_val"])
    heads = {"danger": ("Y_danger_train", "Y_danger_val", val_d), "law": ("Y_law_train", "Y_law_val", val_l)}
    chosen, validation_rows = {}, []
    for head, (train_key, val_key, scores) in heads.items():
        prior = type_prior(data[train_key])
        shares = vote_shares(data["X_val"].numpy(), data["X_train"].numpy(), data[train_key])
        tau, alpha, tries = choose_for_head(scores, shares, prior, data[val_key])
        tau_only = max((t for t in tries if t["alpha"] == 0.0), key=lambda t: t["criterion"])
        plain = next(t for t in tries if t["tau"] == 0.0 and t["alpha"] == 0.0)
        chosen[head] = {"tau": tau, "alpha": alpha, "tau_only": tau_only["tau"]}
        for label, t in (("ensemble only", plain), ("ensemble + tau", tau_only),
                         ("ensemble + tau + vote blend", max(tries, key=lambda t: t["criterion"]))):
            validation_rows.append({"head": head, "step": label, "tau": t["tau"], "alpha": t["alpha"],
                                    "hit_rate": t["hit_rate"], "macro_f1": t["macro_f1"]})
    steps = pd.DataFrame(validation_rows)
    steps.round(4).to_csv(REPORTS / "improve_final_steps.csv", index=False)
    print("\nEnsemble, tau and vote blend, chosen on the validation part only:")
    print(steps.round(4).to_string(index=False))

    # ---- 3. Dev, once per candidate. Guesses of each head are the top of its final score table.
    cards = [a["index"] for a in library]
    Y_danger_all, danger_classes = make_answers(library, "risk_types", cards)
    Y_law_all, law_classes = make_answers(library, "law_names", cards)
    X_library, X_dev = inputs[final["x"]], dev_inputs(final["x"], dev, library)
    train_priors = {"danger": type_prior(data["Y_danger_train"]), "law": type_prior(data["Y_law_train"])}
    all_Y = {"danger": torch.tensor(Y_danger_all, dtype=torch.float32), "law": torch.tensor(Y_law_all, dtype=torch.float32)}
    classes = {"danger": danger_classes, "law": law_classes}

    def guesses_for(scores_pair, use_tau: bool, use_vote: bool) -> dict:
        out = {}
        for head, label in (("danger", "risk_types"), ("law", "law_names")):
            scores = scores_pair[0] if head == "danger" else scores_pair[1]
            tau = chosen[head]["tau"] if use_vote else chosen[head]["tau_only"]
            adjusted = adjust_scores(scores, train_priors[head], tau if use_tau else 0.0)
            alpha = chosen[head]["alpha"] if use_vote else 0.0
            shares = vote_shares(X_dev, X_library, all_Y[head]) if use_vote and alpha > 0 else torch.zeros_like(adjusted)
            final_scores = blend(adjusted, shares, alpha)
            out[label] = [[classes[head][i]] for i in final_scores.argmax(dim=1).tolist()]
        return out

    single = (lambda s: guesses_for((s[0], s[1]), use_tau=False, use_vote=False))(ensemble_scores(networks[:1], X_dev))
    ensemble = ensemble_scores(networks, X_dev)
    candidate_guesses = {
        "A: winning setting, one network": single,
        "B: 5-network ensemble + tau": guesses_for(ensemble, use_tau=True, use_vote=False),
        "C: B + vote blend": guesses_for(ensemble, use_tau=True, use_vote=True),
    }

    frozen = collect_guesses(library, dev)
    scores_rows, comparison_rows = [], []
    for name, guesses in candidate_guesses.items():
        table = scorecard(dev, guesses["risk_types"], guesses["law_names"])
        table.insert(0, "method", name)
        scores_rows.append(table)
        for other in (VOTE, "classifier balanced", "network plain"):
            diff = compare_methods(dev, frozen[other], guesses).rename(columns={"vote": "other", "classifier": "candidate_score"})
            diff.insert(0, "against", other)
            diff.insert(0, "candidate", name)
            comparison_rows.append(diff)
    for name in (VOTE, "classifier balanced", "network plain"):
        table = scorecard(dev, frozen[name]["risk_types"], frozen[name]["law_names"])
        table.insert(0, "method", name)
        scores_rows.append(table)
    dev_scores = pd.concat(scores_rows, ignore_index=True)
    dev_compare = pd.concat(comparison_rows, ignore_index=True)
    dev_scores.round(4).to_csv(REPORTS / "improve_final_dev_scores.csv", index=False)
    dev_compare.round(4).to_csv(REPORTS / "improve_final_dev_vs_others.csv", index=False)

    after = fingerprint(protected)
    print("\noriginals unchanged:", before == after)
    return {"scores": dev_scores, "compare": dev_compare, "unchanged": before == after}


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 300)
    result = run()
    print("\nDev scores:")
    print(result["scores"].round(4).to_string(index=False))
    summary_counts = result["compare"].groupby(["candidate", "against"])["verdict"].value_counts().unstack(fill_value=0)
    print("\nVerdict counts (95% interval of the difference, 16 comparisons each):")
    print(summary_counts.to_string())
