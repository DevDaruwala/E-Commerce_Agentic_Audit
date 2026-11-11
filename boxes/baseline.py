"""The baselines (S3): the simple methods every smarter method must beat.

Each method gives the same shape of answer: ONE list of guesses per dev alert, in the
same order as the dev alerts. Then boxes/scorecard.py marks every method the same way.

  luck           says the most common danger (or law) of the whole library, for every alert
  category rule  says the most common danger (or law) of the alert's category in the library
  vote           finds the 5 nearest library alerts and says what most of them say

Only the library and the dev alerts are read. The test split is never touched.
Run it with:  python -m boxes.baseline
"""
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from boxes.probes import BGE, V_PLAIN, embed_dev_queries, library_vectors, load_dev, load_library, top_k_neighbours
from boxes.scorecard import scorecard

# The two things we guess. The key is the field in the alert, the value is a short name.
LABELS = {"risk_types": "danger", "law_names": "law"}

# The vote uses the 5 closest library alerts, as in the probes.
K = 5

# Where the finished table is saved.
BASELINE_CSV = Path(__file__).resolve().parent.parent / "reports" / "baseline_table.csv"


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


def run_baselines(save: bool = True) -> pd.DataFrame:
    """Mark luck, the category rule and the vote with the scorecard. One table for all.

    Out: one row per method and view, with the number of rows and the four scores.
    """
    # Read only the library and the dev alerts.
    library, dev = load_library(), load_dev()

    # The vote needs the nearest neighbours of every dev alert (found once, used twice).
    neighbours = find_neighbours(dev, library)

    # Every method gives its guesses for the danger and for the law.
    methods = {
        "luck": lambda label: luck_guesses(library, len(dev), label),
        "category rule": lambda label: category_rule_guesses(library, dev, label),
        "vote (5 neighbours)": lambda label: vote_guesses(neighbours, library, label),
    }

    # Mark each method with the SAME scorecard and stack the tables.
    tables = []
    for name, make_guesses in methods.items():
        table = scorecard(dev, make_guesses("risk_types"), make_guesses("law_names"))
        table.insert(0, "method", name)
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)

    # Save the table so we can read it again later.
    if save:
        BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
        result.round(4).to_csv(BASELINE_CSV, index=False)
    return result


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(run_baselines().round(4).to_string(index=False))
    print(f"\nsaved to {BASELINE_CSV}")
