"""Experiment 3 of S4: train the classifier on a library with FEWER Chemical alerts.

The idea (random undersampling): Chemical is 51% of the library, so the learner leans toward
it. We make a NEW, smaller library for training only: every alert without Chemical, plus a
random part of the alerts with Chemical. Then we train the plain classifier (no class weights)
on it, so we see the sampling effect on its own.

Safety rules:
  - The original library (data/splits/library.jsonl), its saved embeddings (data/embeddings/)
    and ChromaDB (data/chroma/) are only READ. At the end we prove they did not change.
  - The new library and its embeddings go in their own folder: data/experiments/undersample_chemical/
  - The vote still uses the ORIGINAL library. Only the classifier trains on the smaller one.
  - Dev is only used for scoring. The test split is never read.

Run it with:  python -m boxes.undersample
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from boxes.baseline import CLASSIFIERS, LABELS, VOTE, collect_guesses, compare_methods
from boxes.classifier import classifier_guess, make_answers, train_classifier
from boxes.preprocessing import DATA_DIR, SPLITS_DIR
from boxes.probes import BGE, V_PLAIN, embed_dev_queries, library_vectors, load_dev, load_library
from boxes.scorecard import scorecard
from boxes.similar_alerts import EMBEDDINGS_DIR, CHROMA_DIR, embed_library, load_embeddings, save_embeddings

# The new library and its embeddings live here, apart from everything else.
EXPERIMENT_DIR = DATA_DIR / "experiments" / "undersample_chemical"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

# How many alerts WITH Chemical we keep. 2,146 is the size of Injuries, the next biggest danger.
KEEP_CHEMICAL = 2146

# The name of this method in the tables.
METHOD = "classifier plain, Chemical undersampled"


def undersample_chemical(library: list[dict], keep_chemical: int = KEEP_CHEMICAL, seed: int = 0) -> list[dict]:
    """A new, smaller library: every alert without Chemical, plus keep_chemical random alerts with it.

    The alerts keep the order they had in the library. The input list is not changed.
    The same seed always picks the same alerts.
    """
    # Step 1: the positions of the alerts that have Chemical (a missing list counts as none).
    with_chemical = [i for i, alert in enumerate(library) if "Chemical" in (alert["risk_types"] or [])]
    if keep_chemical > len(with_chemical):
        raise ValueError(f"asked to keep {keep_chemical} Chemical alerts but the library has only {len(with_chemical)}.")

    # Step 2: pick keep_chemical of them by chance, with a fixed seed (no repeats).
    rng = np.random.default_rng(seed)
    kept = set(rng.choice(with_chemical, size=keep_chemical, replace=False).tolist())

    # Step 3: keep an alert if it has no Chemical, or if it was picked. The order stays the same.
    chemical_positions = set(with_chemical)
    return [alert for i, alert in enumerate(library) if i not in chemical_positions or i in kept]


def fingerprint(paths: list[Path]) -> dict[str, str]:
    """A short fingerprint (SHA-256) of each file. If a file changes by one byte, its fingerprint changes."""
    result = {}
    for path in paths:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        result[str(path.relative_to(DATA_DIR.parent))] = digest.hexdigest()[:16]
    return result


def originals_to_protect() -> list[Path]:
    """The files that must not change: the library, its saved bge embeddings, and ChromaDB."""
    short = BGE.split("/")[-1]
    return [
        SPLITS_DIR / "library.jsonl",
        EMBEDDINGS_DIR / f"{V_PLAIN}__{short}.npy",
        EMBEDDINGS_DIR / f"{V_PLAIN}__{short}_cards.json",
        CHROMA_DIR / "chroma.sqlite3",
    ]


def build_new_library(new_library: list[dict], folder: Path = EXPERIMENT_DIR):
    """Write the new library and CREATE ITS EMBEDDINGS (a real embedding run, not a copy).

    Out: (table, card_numbers) of the new library, also saved in `folder`.
    """
    folder.mkdir(parents=True, exist_ok=True)

    # The new library as a .jsonl file, one alert per line, like data/splits/library.jsonl.
    with open(folder / "library.jsonl", "w", encoding="utf-8") as f:
        for alert in new_library:
            f.write(json.dumps(alert, ensure_ascii=False) + "\n")

    # The embeddings: the same model and the same sentence recipe as the original library.
    table, card_numbers = embed_library(new_library, V_PLAIN, BGE)
    save_embeddings(table, card_numbers, V_PLAIN, BGE, folder=folder / "embeddings")
    return table, card_numbers


def run_experiment(keep_chemical: int = KEEP_CHEMICAL, seed: int = 0) -> dict:
    """Do the whole experiment and save two tables in reports/. Returns the main numbers."""
    # 1. Fingerprint the originals BEFORE we do anything.
    protected = originals_to_protect()
    before = fingerprint(protected)

    # 2. Read the original library and dev (read only), and make the smaller library.
    library, dev = load_library(), load_dev()
    new_library = undersample_chemical(library, keep_chemical, seed)
    count = lambda alerts, value, label="risk_types": sum(value in (a[label] or []) for a in alerts)
    print(f"library: {len(library)} alerts, {count(library, 'Chemical')} with Chemical, "
          f"{count(library, 'Cosmetic Products Regulation', 'law_names')} with the cosmetic law")
    print(f"new library: {len(new_library)} alerts, {count(new_library, 'Chemical')} with Chemical, "
          f"{count(new_library, 'Cosmetic Products Regulation', 'law_names')} with the cosmetic law")

    # 3. Create the embeddings of the new library (a real run), and check them against
    #    the original embeddings of the SAME alerts: the numbers must be the same.
    X_new, new_cards = build_new_library(new_library)
    X_old, old_cards = load_embeddings(V_PLAIN, BGE)
    row_of = {card: row for row, card in enumerate(old_cards)}
    old_rows = X_old[[row_of[card] for card in new_cards]]
    biggest_difference = float(np.abs(X_new - old_rows).max())
    print(f"new embeddings {X_new.shape}; biggest difference from the original numbers: {biggest_difference:.2e}")

    # 4. Train the plain classifier on the NEW library only, for the danger and for the law.
    X_dev, _ = embed_dev_queries(dev, BGE)
    guesses = {}
    for label in LABELS:
        Y, classes = make_answers(new_library, label, new_cards)
        model = train_classifier(X_new, Y, balanced=False, seed=seed)
        guesses[label] = classifier_guess(model, X_dev, classes)

    # 5. Mark it with the scorecard, next to the methods we already have (the original library).
    others = collect_guesses(library, dev)
    others[METHOD] = guesses
    rows = []
    for name in (VOTE, *CLASSIFIERS, METHOD):
        table = scorecard(dev, others[name]["risk_types"], others[name]["law_names"])
        table.insert(0, "method", name)
        rows.append(table)
    scores = pd.concat(rows, ignore_index=True)
    scores.round(4).to_csv(REPORTS_DIR / "undersample_experiment.csv", index=False)

    # 6. Is it better than the vote, and than the class weights? 95% interval of each difference.
    comparisons = []
    for base_name in (VOTE, "classifier balanced", "classifier plain"):
        table = compare_methods(dev, others[base_name], guesses)
        table.insert(0, "against", base_name)
        comparisons.append(table.rename(columns={"vote": "other", "classifier": "undersampled"}))
    compare = pd.concat(comparisons, ignore_index=True)
    compare.round(4).to_csv(REPORTS_DIR / "undersample_vs_others.csv", index=False)

    # 7. Fingerprint the originals AFTER, and prove they are the same.
    after = fingerprint(protected)
    unchanged = before == after
    print("\noriginals unchanged:", unchanged)
    for name, value in after.items():
        print(f"  {name}: {before[name]} -> {value}")
    return {"unchanged": unchanged, "biggest_difference": biggest_difference, "scores": scores, "compare": compare}


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    result = run_experiment()
    print("\nScorecard (original-library methods and the undersampled classifier):")
    print(result["scores"].round(4).to_string(index=False))
    print("\nUndersampled classifier MINUS each other method (95% interval of the difference):")
    print(result["compare"].round(4).to_string(index=False))
