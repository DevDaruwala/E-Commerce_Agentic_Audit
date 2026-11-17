"""The baselines (S3): the simple methods every smarter method must beat.

Each method gives the same shape of answer: ONE list of guesses per dev alert, in the
same order as the dev alerts. Then boxes/scorecard.py marks every method the same way.

  luck           says the most common danger (or law) of the whole library, for every alert
  category rule  says the most common danger (or law) of the alert's category in the library
  vote           finds the 5 nearest library alerts and says what most of them say
  classifier     (S4) logistic regression trained on the library, with class weights off and on
  network        (S5) one PyTorch network with two heads (danger and law), weights off and on

Only the library and the dev alerts are read. The test split is never touched.
Run it with:  python -m boxes.baseline
"""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from boxes.classifier import classifier_guess, make_answers, train_classifier
from boxes.network import make_network, make_tensors, network_guess, train_network
from boxes.probe_groups import bootstrap_stat
from boxes.probes import BGE, V_PLAIN, embed_dev_queries, library_vectors, load_dev, load_library, top_k_neighbours
from boxes.scorecard import VIEWS, is_right, pick_rows, scorecard

# The two things we guess. The key is the field in the alert, the value is a short name.
LABELS = {"risk_types": "danger", "law_names": "law"}

# The vote uses the 5 closest library alerts, as in the probes.
K = 5

# Where the finished tables are saved.
BASELINE_CSV = Path(__file__).resolve().parent.parent / "reports" / "baseline_table.csv"
COMPARE_CSV = Path(__file__).resolve().parent.parent / "reports" / "classifier_vs_vote.csv"

# The method we compare the classifier against (the strongest baseline), and the two classifiers.
VOTE = "vote (5 neighbours)"
CLASSIFIERS = ("classifier plain", "classifier balanced")
NETWORKS = ("network plain", "network balanced")
NETWORK_COMPARE_CSV = Path(__file__).resolve().parent.parent / "reports" / "network_vs_others.csv"


def luck_guesses(library: list[dict], n_alerts: int, label: str) -> list[list[str]]:
    """Luck: the most common value of the whole library, for every alert.

    label is "risk_types" or "law_names". Out: n_alerts lists, each like ["Chemical"].
    Real example: the most common danger in the library is "Chemical".
    """
    # Count how often each value appears in the library (a missing list counts as empty).
    counts = Counter(value for alert in library for value in (alert[label] or []))
    # The most common value. most_common(1) gives [(value, count)], so we take [0][0].
    most_common = counts.most_common(1)[0][0]
    # The same guess, repeated once per alert.
    return [[most_common] for _ in range(n_alerts)]


def category_rule_guesses(library: list[dict], alerts: list[dict], label: str) -> list[list[str]]:
    """Category rule: the most common value of the alert's category in the library.

    Real example: category "Cosmetics" -> "Chemical"; "Toys" -> "Choking".
    A category the library has never seen gets no guess (an empty list).
    """
    # For each category, count how often each value appears in the library.
    per_category = defaultdict(Counter)
    for alert in library:
        per_category[alert["category"]].update(alert[label] or [])

    # The rule: category -> its most common value. Skip a category with no values at all.
    rule = {category: counts.most_common(1)[0][0] for category, counts in per_category.items() if counts}

    # One guess per alert: the rule's answer, or an empty list if the category is unknown.
    return [[rule[alert["category"]]] if alert["category"] in rule else [] for alert in alerts]


def find_neighbours(dev: list[dict], library: list[dict], k: int = K):
    """For every dev alert, the card numbers of its k nearest library alerts (closest first).

    It reuses the probe code: the saved library numbers, the dev query numbers (saved
    after the first run) and the nearest-neighbour search. We use "bge plain": the
    sentence is category + product + description, and never holds the risk text.
    """
    # The saved numbers of the library: one row of 768 numbers per library card.
    table, card_numbers, _ = library_vectors(V_PLAIN, BGE)
    # The numbers of the dev alerts, made the same way (the first run takes a few minutes).
    queries, _ = embed_dev_queries(dev, BGE)
    # The k closest library cards of every dev alert. We keep only the card numbers.
    neighbour_ids, _ = top_k_neighbours(queries, table, card_numbers, k=k)
    return neighbour_ids


def vote_guesses(neighbour_ids, library: list[dict], label: str) -> list[list[str]]:
    """Vote: the value most of the 5 neighbours have (each value of each neighbour is one vote).

    A tie goes to the closest neighbour that has one of the tied values (the first one
    alphabetically if it has several). This is the same rule the probes use, so the
    numbers can be compared. If no neighbour has any value, the guess is an empty list.
    """
    # A lookup: card number -> the values of that library card.
    values_of = {alert["index"]: list(alert[label] or []) for alert in library}

    guesses = []
    for neighbours in neighbour_ids:
        # Count the votes: every value of every neighbour is one vote.
        votes = Counter(value for number in neighbours for value in values_of[int(number)])
        if not votes:
            guesses.append([])       # nobody has a value: no guess
            continue

        # The values with the most votes (more than one means a tie).
        top = max(votes.values())
        tied = {value for value, count in votes.items() if count == top}

        # Tie rule: walk the neighbours from the closest, take the first one that has a tied value.
        for number in neighbours:
            candidates = sorted(set(values_of[int(number)]) & tied)
            if candidates:
                guesses.append([candidates[0]])
                break
    return guesses


def network_guesses(library: list[dict], X: np.ndarray, card_numbers: list[int], X_dev: np.ndarray,
                    balanced: bool, seed: int = 0):
    """Train one network on the library (never on dev) and guess the danger and the law for dev.

    Out: ({"risk_types": guesses, "law_names": guesses}, history). The validation part used for
    early stopping is a part of the LIBRARY (whole twin groups), so dev is only used for scoring.
    """
    # The two answer tables, the twin group of each row (in X's order), and the tensors.
    by_number = {alert["index"]: alert for alert in library}
    Y_danger, danger_classes = make_answers(library, "risk_types", card_numbers)
    Y_law, law_classes = make_answers(library, "law_names", card_numbers)
    twin_groups = [by_number[number]["twin_group"] for number in card_numbers]
    data = make_tensors(X, Y_danger, Y_law, twin_groups)

    # Build the empty network, train it with early stopping, then guess on dev.
    network = make_network(X.shape[1], len(danger_classes), len(law_classes), seed=seed)
    network, history = train_network(network, data, balanced=balanced, seed=seed)
    danger, law = network_guess(network, X_dev, danger_classes, law_classes)
    return {"risk_types": danger, "law_names": law}, history


def collect_guesses(library: list[dict], dev: list[dict]) -> dict[str, dict[str, list[list[str]]]]:
    """The guesses of every method: {method name: {"risk_types": guesses, "law_names": guesses}}.

    Each method gives one list of guesses per dev alert, in the dev order. The classifiers are
    trained on the library only (never on dev), once for each setting. We do not tune anything.
    """
    # The vote needs the nearest neighbours of every dev alert (found once, used twice).
    neighbours = find_neighbours(dev, library)

    # The classifier needs X: the library numbers (with their card numbers) and the dev numbers.
    # Both are "bge plain": category + product + description, never the risk text.
    X, card_numbers, _ = library_vectors(V_PLAIN, BGE)
    X_dev, _ = embed_dev_queries(dev, BGE)

    guesses = {}
    for label in LABELS:
        guesses.setdefault("luck", {})[label] = luck_guesses(library, len(dev), label)
        guesses.setdefault("category rule", {})[label] = category_rule_guesses(library, dev, label)
        guesses.setdefault(VOTE, {})[label] = vote_guesses(neighbours, library, label)

        # S4: the answer table Y for this label, then one model for each weight setting.
        Y, classes = make_answers(library, label, card_numbers)
        for name, balanced in (("classifier plain", False), ("classifier balanced", True)):
            model = train_classifier(X, Y, balanced=balanced)
            guesses.setdefault(name, {})[label] = classifier_guess(model, X_dev, classes)

    # S5: one network with two heads, for each weight setting (one run each, seed 0).
    for name, balanced in ("network plain", False), ("network balanced", True):
        guesses[name], _ = network_guesses(library, X, card_numbers, X_dev, balanced)
    return guesses


def run_baselines(save: bool = True, guesses: dict | None = None) -> pd.DataFrame:
    """Mark every method with the scorecard. One table for all.

    Out: one row per method and view, with the number of rows and the four scores.
    """
    # Read only the library and the dev alerts.
    library, dev = load_library(), load_dev()
    if guesses is None:
        guesses = collect_guesses(library, dev)

    # Mark each method with the SAME scorecard and stack the tables.
    tables = []
    for name, by_label in guesses.items():
        table = scorecard(dev, by_label["risk_types"], by_label["law_names"])
        table.insert(0, "method", name)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)

    # Save the table so we can read it again later.
    if save:
        BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
        result.round(4).to_csv(BASELINE_CSV, index=False)
    return result


def _tables_for(dev: list[dict], guesses: list[list[str]], label: str):
    """One-hot tables for fast scoring on many resamples: true T, guessed P, and the hits.

    T and P have one row per dev alert and one column per type that is true somewhere in dev.
    A guess that is never true anywhere has no column (the same as rule 1 of macro_f1).
    hit[i] is 1 if alert i has at least one right guess (is_right).
    """
    truths = [alert[label] or [] for alert in dev]
    types = sorted({one_type for values in truths for one_type in values})
    column = {one_type: i for i, one_type in enumerate(types)}
    T = np.zeros((len(dev), len(types)))
    P = np.zeros((len(dev), len(types)))
    for row, (true_values, guessed) in enumerate(zip(truths, guesses)):
        for one_type in true_values:
            T[row, column[one_type]] = 1
        for one_type in guessed:
            if one_type in column:
                P[row, column[one_type]] = 1
    hit = np.array([is_right(guessed, true_values) for guessed, true_values in zip(guesses, truths)], dtype=float)
    return T, P, hit


def _macro_f1_of_rows(T: np.ndarray, P: np.ndarray, rows: np.ndarray) -> float:
    """Macro-F1 of the chosen rows. Only types that are true in these rows are averaged.

    It gives the same number as scorecard's macro_f1 (checked in the tests); it is just fast
    enough to repeat 1,000 times.
    """
    t, p = T[rows], P[rows]
    hits = (p * t).sum(axis=0)
    wrong = (p * (1 - t)).sum(axis=0)
    misses = (t * (1 - p)).sum(axis=0)
    present = t.sum(axis=0) > 0
    # F1 of a type = 2 hits / (2 hits + wrong guesses + misses), and 0 if nothing happened.
    f1 = np.where(2 * hits + wrong + misses > 0, 2 * hits / np.maximum(2 * hits + wrong + misses, 1e-12), 0.0)
    return float(f1[present].mean())


def compare_methods(dev: list[dict], base: dict, challenger: dict, n_boot: int = 1000) -> pd.DataFrame:
    """Is the challenger really better than the base, or is the gap just noise?

    base, challenger = {"risk_types": guesses, "law_names": guesses} of two methods.
    For every label, view and measure we take the difference (challenger minus base) on the
    same alerts, and resample the alerts 1,000 times (seed 0) to get a 95% interval for it.
      interval fully above 0 -> "better";  fully below 0 -> "worse";  it contains 0 -> "tie"
    """
    rows = []
    for label, label_name in LABELS.items():
        T_base, P_base, hit_base = _tables_for(dev, base[label], label)
        T_new, P_new, hit_new = _tables_for(dev, challenger[label], label)
        measures = {
            "hit rate": (lambda r: hit_base[r].mean(), lambda r: hit_new[r].mean()),
            "macro-F1": (lambda r: _macro_f1_of_rows(T_base, P_base, r), lambda r: _macro_f1_of_rows(T_new, P_new, r)),
        }
        for view, (without_copies, without_chemical) in VIEWS.items():
            view_rows = np.array(pick_rows(dev, without_copies=without_copies, without_chemical=without_chemical))
            for measure, (score_base, score_new) in measures.items():
                # statistic(positions): the difference on a resample of this view's alerts.
                difference, low, high = bootstrap_stat(
                    len(view_rows), lambda p: score_new(view_rows[p]) - score_base(view_rows[p]), n_boot=n_boot
                )
                rows.append({
                    "label": label_name, "view": view, "measure": measure, "rows": len(view_rows),
                    "vote": score_base(view_rows), "classifier": score_new(view_rows),
                    "difference": difference, "low": low, "high": high,
                    "verdict": "better" if low > 0 else "worse" if high < 0 else "tie",
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    library_alerts, dev_alerts = load_library(), load_dev()
    all_guesses = collect_guesses(library_alerts, dev_alerts)

    # The baseline table: every method through the scorecard.
    print(run_baselines(guesses=all_guesses).round(4).to_string(index=False))
    print(f"\nsaved to {BASELINE_CSV}")

    # Gate 2: each classifier against the vote, with a 95% interval for the difference.
    comparisons = []
    for classifier_name in CLASSIFIERS:
        table = compare_methods(dev_alerts, all_guesses[VOTE], all_guesses[classifier_name])
        table.insert(0, "challenger", classifier_name)
        comparisons.append(table)
    compare = pd.concat(comparisons, ignore_index=True)
    compare.round(4).to_csv(COMPARE_CSV, index=False)
    print("\nClassifier minus vote (95% interval of the difference):")
    print(compare.round(4).to_string(index=False))
    print(f"\nsaved to {COMPARE_CSV}")

    # S5: each network against the vote and against the logistic regression with weights.
    network_comparisons = []
    for network_name in NETWORKS:
        for other in (VOTE, "classifier balanced"):
            table = compare_methods(dev_alerts, all_guesses[other], all_guesses[network_name])
            table = table.rename(columns={"vote": "other", "classifier": "network"})
            table.insert(0, "against", other)
            table.insert(0, "challenger", network_name)
            network_comparisons.append(table)
    network_compare = pd.concat(network_comparisons, ignore_index=True)
    network_compare.round(4).to_csv(NETWORK_COMPARE_CSV, index=False)
    print("\nNetwork minus another method (95% interval of the difference):")
    print(network_compare.round(4).to_string(index=False))
    print(f"\nsaved to {NETWORK_COMPARE_CSV}")
