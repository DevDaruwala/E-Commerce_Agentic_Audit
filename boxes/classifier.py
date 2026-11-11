"""The classifier (S4): learn the danger and the law from the library.

Block 1 of 4: make_answers. It builds Y, the table of true answers the model learns from.
Block 2 of 4: train_classifier. It learns the link between X and Y.
(Later blocks: classifier_guesses, scoring.)

A model needs two tables:
  X = the 768 numbers of each library alert (the question)   -> already saved by build_embeddings
  Y = the true dangers (or laws) of each library alert (the answer) -> built here
Row 5 of X and row 5 of Y must be the SAME alert. That is why we build Y by card number.
"""
import numpy as np
# LogisticRegression answers ONE yes/no question. OneVsRestClassifier runs one of them
# for every column of Y, so we get one recipe per danger (or per law).
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


def make_answers(alerts: list[dict], label: str, card_numbers: list[int]) -> tuple[np.ndarray, list[str]]:
    """Turn the true values of the library alerts into a table of 0s and 1s.

    alerts       = the library alerts (each has an "index", its card number, and the label field)
    label        = "risk_types" for the danger, "law_names" for the law
    card_numbers = the card number of each row of X, in X's row order
    Out: (Y, classes)
      Y       = one row per card number (in that order), one column per type, 1 = true
      classes = the type names, A to Z; column 0 of Y is classes[0], and so on

    Real example: label "risk_types", card_numbers [2, 4, 13]
      card 2 (Chemical, Choking), card 4 (Injuries), card 13 (Microbiological)
      classes = ["Chemical", "Choking", "Injuries", "Microbiological"]
      Y = [[1, 1, 0, 0],
           [0, 0, 1, 0],
           [0, 0, 0, 1]]

    Rules we agreed:
      1. a card number is not in the alerts       -> stop with an error
      2. an alert has no values (empty or None)   -> its row is all 0s (kept)
      3. the same card number appears twice       -> stop with an error
      4. the same value twice in one alert        -> a single 1
      5. card_numbers is empty                    -> stop with an error
      6. the label field is missing from an alert -> stop with an error (probably a typo)
    """
    # Rule 5: with no cards there is nothing to learn from, so we stop.
    if len(card_numbers) == 0:
        raise ValueError("card_numbers is empty: there is nothing to build answers for.")

    # Rule 3: every card appears once in X, so a repeat means something is wrong.
    if len(set(card_numbers)) != len(card_numbers):
        raise ValueError("a card number appears more than once in card_numbers.")

    # Step 1: a lookup from card number to alert, so we find each alert by its number
    # and never by its position in the list.
    by_number = {alert["index"]: alert for alert in alerts}

    # Step 2: go through the card numbers in X's order and collect each alert's true values.
    values_per_card = []
    for number in card_numbers:
        # Rule 1: row 5 of X must have a row 5 in Y, so a missing card is an error
        # (skipping it would shift every row after it).
        if number not in by_number:
            raise ValueError(f"card number {number} is not in the alerts.")
        alert = by_number[number]

        # Rule 6: a missing field is a typo like "risk_type". We stop, because every
        # row would otherwise become all 0s and the model would learn nothing.
        if label not in alert:
            raise ValueError(f"alert {number} has no field called '{label}'.")

        # Rules 2 and 4: "or []" turns None into an empty list (all 0s later).
        # set() removes repeats, so ["Fire", "Fire"] counts once.
        values_per_card.append(set(alert[label] or []))

    # Step 3: the columns = every type that appears anywhere, sorted A to Z.
    classes = sorted(set().union(*values_per_card))
    if not classes:
        # Not one of our 6 rules, but a consequence of them: no type at all means a table
        # with 0 columns, and a model cannot learn from that.
        raise ValueError(f"no alert has any value for '{label}'.")

    # Step 4: a table of 0s with one row per card and one column per type ...
    column_of = {one_type: column for column, one_type in enumerate(classes)}
    Y = np.zeros((len(values_per_card), len(classes)), dtype=int)
    # ... and a 1 wherever the type is true for that card.
    for row, values in enumerate(values_per_card):
        for one_type in values:
            Y[row, column_of[one_type]] = 1

    # Step 5: the table and the column names.
    return Y, classes


def train_classifier(X: np.ndarray, Y: np.ndarray, balanced: bool = False, seed: int = 0) -> OneVsRestClassifier:
    """Learn the link between X (the 768 numbers) and Y (the true answers). Block 2.

    X        = one row of numbers per library alert
    Y        = one row of 0s and 1s per library alert (from make_answers), same row order as X
    balanced = True: a mistake on a rare type costs more (class weights). False: all cost the same.
    seed     = a fixed starting point, so the same data gives the same model every time
    Out: the trained model. model.predict_proba(new_X) gives a table of chances (0 to 1),
         one row per new alert and one column per column of Y.

    Real example: the library, label "risk_types": X is 11,913 x 768 and Y is 11,913 x 18.
    The model has 18 yes/no recipes, and predict_proba(X[:3]) is a 3 x 18 table of chances.

    Rules we agreed:
      1. X and Y have a different number of rows -> stop with an error
      2. X has no rows                           -> stop with an error
      3. a column of Y has only one value        -> stop with an error, naming the column
      4. a type has very few examples            -> train anyway
      5. X has missing numbers (NaN)             -> stop with an error
      6. Y has numbers other than 0 and 1        -> stop with an error
    """
    # Make sure we work with plain number tables, even if we were handed lists.
    X = np.asarray(X)
    Y = np.asarray(Y)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must both be tables (2 dimensions: rows and columns).")

    # Step 1 and rule 2: with no rows there is nothing to learn from.
    if len(X) == 0:
        raise ValueError("X has no rows: there is nothing to learn from.")

    # Step 1 and rule 1: row 5 of X must be the same alert as row 5 of Y.
    if len(X) != len(Y):
        raise ValueError(f"X has {len(X)} rows but Y has {len(Y)} rows.")

    # Rule 5: the embeddings never have gaps, so a gap means something broke earlier.
    if np.isnan(X).any():
        raise ValueError("X has missing numbers (NaN).")

    # Rule 6: Y is a yes/no table, so every number must be 0 or 1.
    if not np.isin(Y, [0, 1]).all():
        raise ValueError("Y must only hold 0 and 1.")

    # Rule 3: a column that is all 0s (no example) or all 1s (everything has it) cannot be learned.
    # We count the 1s in every column; 0 or all-of-them is a problem. Rule 4 needs no code:
    # a type with 1 or 2 examples passes this check and is trained like any other.
    ones_per_column = Y.sum(axis=0)
    bad_columns = np.where((ones_per_column == 0) | (ones_per_column == len(Y)))[0]
    if len(bad_columns) > 0:
        raise ValueError(f"column(s) {bad_columns.tolist()} of Y have only one value (all 0s or all 1s).")

    # Step 2: the weight setting. "balanced" makes a mistake on a rare type cost more,
    # in proportion to how rare it is. None means every mistake costs the same.
    class_weight = "balanced" if balanced else None

    # Step 3: one yes/no logistic regression, with enough steps (max_iter) to finish learning
    # and a fixed seed (random_state). We keep the default strength setting C: no tuning on dev.
    one_recipe = LogisticRegression(class_weight=class_weight, max_iter=1000, random_state=seed)
    # OneVsRestClassifier makes a copy of it for every column of Y.
    model = OneVsRestClassifier(one_recipe)

    # Step 4: fit = show the model X and Y and let it adjust its weights.
    model.fit(X, Y)

    # Step 5: the trained model.
    return model


def classifier_guess(model: OneVsRestClassifier, X_new: np.ndarray, classes: list[str]) -> list[list[str]]:
    """Turn the model's chances into one guess per alert: the type with the highest chance. Block 3.

    model   = the trained model from train_classifier
    X_new   = one row of 768 numbers per alert (here the dev alerts, made without risk text)
    classes = the type names from make_answers, A to Z; column 0 of the chances is classes[0]
    Out: one list of guesses per alert, in the same order as X_new, like [["Injuries"], ["Chemical"]].
         This is the same shape as luck, the category rule and the vote, so scorecard can mark it.

    Real-style example: classes ["Chemical", "Choking", "Fire", "Injuries"]
      alert A has chances 0.07, 0.12, 0.31, 0.61 -> ["Injuries"]
      alert B has chances 0.88, 0.10, 0.02, 0.05 -> ["Chemical"]
    If two types tie for the highest chance, the first one in classes wins (A to Z).
    """
    # Step 1: the chances of every alert. One row per alert, one column per type, each 0 to 1.
    # (We use predict_proba, not predict: predict uses a 0.5 cut-off and many alerts
    # would get no guess at all.)
    chances = model.predict_proba(X_new)

    # Step 2: for each row, the column number of the highest chance.
    # argmax gives the FIRST highest column when there is a tie.
    best_column = np.argmax(chances, axis=1)

    # Steps 3 to 5: turn each column number into a type name and put it in a list of one.
    # The order stays the same as X_new, so guess 5 belongs to alert 5.
    return [[classes[column]] for column in best_column]
