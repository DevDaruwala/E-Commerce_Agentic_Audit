"""Check macro_f1 on the real dev data against a number we did NOT compute with it.

The probes (boxes/probe_groups.py) already measured the category rule on dev and saved the
result in reports/probe_results/F21_compare_k5.csv (row "baseline", metric "macro_f1" and
"vote_accuracy"). The probes use their own code, so if macro_f1 and hit_rate give the same
numbers, two independent pieces of code agree.

The category rule = for a new alert, say the most common danger of that alert's category
in the library.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from boxes.scorecard import hit_rate, macro_f1

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
PROBE_CSV = ROOT / "reports" / "probe_results" / "F21_compare_k5.csv"


def _read_split(name: str) -> list[dict]:
    """Read one cleaned split (library, dev or test) from data/splits/."""
    with open(SPLITS / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _probe_baseline(metric: str) -> float:
    """The probes' number for the category rule (the row "baseline" in F21_compare_k5.csv)."""
    with open(PROBE_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["collection_id"] == "baseline" and row["metric"] == metric:
                return float(row["value"])
    raise KeyError(metric)


@pytest.mark.skipif(
    not ((SPLITS / "dev.jsonl").exists() and PROBE_CSV.exists()),
    reason="data/splits or the probe results are not on this machine",
)
def test_category_rule_on_dev_matches_the_probe_numbers():
    library, dev = _read_split("library"), _read_split("dev")

    # For each library category, count how often each danger appears.
    counts = defaultdict(Counter)
    for alert in library:
        counts[alert["category"]].update(alert["risk_types"] or [])
    # The rule's answer for a category = its most common danger.
    rule = {category: c.most_common(1)[0][0] for category, c in counts.items() if c}

    # One guess per dev alert; an unseen category gives "" (counts as no guess).
    guesses = [[rule.get(alert["category"], "")] for alert in dev]
    truths = [alert["risk_types"] or [] for alert in dev]

    # The probes rounded their numbers to 4 decimals, so we allow that much difference.
    assert macro_f1(guesses, truths) == pytest.approx(_probe_baseline("macro_f1"), abs=1e-4)
    assert hit_rate(guesses, truths) == pytest.approx(_probe_baseline("vote_accuracy"), abs=1e-4)
