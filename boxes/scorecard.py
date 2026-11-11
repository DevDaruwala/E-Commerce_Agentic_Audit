"""The scorecard: one fixed way of marking every method (S2).

Box 1 of 4: is_right. It marks ONE alert as right or wrong.
Box 2 of 4: macro_f1. It gives the fair average, and scikit-learn does the counting.
Box 3 of 4: pick_rows. It picks which alerts to score on.
Box 4 of 4: hit_rate and scorecard. They join the boxes above into one table.
"""
# pandas gives us the table that scorecard hands back.
import pandas as pd
# scikit-learn is the standard Python library for this kind of marking.
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer


def is_right(guesses: list[str], truth: list[str] | None) -> bool:
    """True if at least one guess is in the true list, otherwise False (Rule A, "hit").

    Real example: dev alert 12113 (SR/02431/25), "Passenger car", true dangers
    ["Fire", "Injuries"]. The guess ["Injuries"] names one of them, so: True.

    Rules we agreed:
      - empty guess list              -> False
      - empty true list               -> False
      - true value missing (None)     -> treated as an empty list, so False
      - guesses is one text, not list -> stop with an error (a text is a list of letters)
      - a guess that is "" (empty)    -> a normal miss, so False
      - spelling must match exactly   -> "fire" is not "Fire"
    """
    # Rule 4: a plain text like "Fire" would be read letter by letter (F, i, r, e).
    # That mistake would stay silent, so we stop loudly instead.
    if isinstance(guesses, str):
        raise TypeError("guesses must be a list of texts, not one text. Use ['Fire'], not 'Fire'.")

    # Rule 3: a missing true value (None) is treated as "no true values".
    # Rules 1 and 2 need no extra code: with an empty list, the loop below finds nothing.
    true_values = truth or []

    # Steps 2 and 3: look at the guesses one by one and check each against the truth.
    # "==" inside "in" compares exact text, so "fire" will not match "Fire" (Rule 6).
    # A guess of "" is checked like any other guess and simply misses (Rule 5).
    for guess in guesses:
        if guess in true_values:
            # Step 4: one match is enough, so we can answer True straight away.
            return True

    # Step 5: no guess matched (or there were no guesses at all).
    return False


def _check_alerts(guesses: list[list[str]], truths: list[list[str] | None]) -> None:
    """Stop with an error if the input is bad. Used by macro_f1 and hit_rate."""
    # Rule 3: with no alerts there is nothing to mark, so we stop (a 0.0 would hide a bug).
    if len(guesses) == 0:
        raise ValueError("macro_f1 needs at least one alert.")

    # Rule 4: alert 5 of the guesses must be marked against alert 5 of the truths.
    if len(guesses) != len(truths):
        raise ValueError(f"guesses has {len(guesses)} alerts but truths has {len(truths)}.")

    # Rule 8: a plain text would be read letter by letter, so we stop loudly.
    for alert_guesses in guesses:
        if isinstance(alert_guesses, str):
            raise TypeError("each alert's guesses must be a list of texts, not one text.")




def macro_f1(guesses: list[list[str]], truths: list[list[str] | None]) -> float:
    """The average F1 over every type that appears in the true lists (one number, 0 to 1).

    The work is done by scikit-learn (the job way).

    Real-style example (4 alerts):
      guesses [["Fire"], ["Fire"], ["Choking"], ["Chemical"]]
      truths  [["Fire", "Injuries"], ["Choking"], ["Choking"], ["Chemical"]]
      -> Fire 0.667, Choking 0.667, Injuries 0, Chemical 1.0 -> macro-F1 = 0.583

    Rules we agreed:
      1. a guessed type that is never true         -> not averaged
      2. a true type that is never guessed         -> F1 = 0, stays in the average
      3. no alerts at all                          -> stop with an error
      4. guesses and truths of different lengths   -> stop with an error
      5. an alert with no true values              -> row stays; its guesses are wrong guesses
      6. a guess that is "" (empty text)           -> counts as no guess
      7. the same guess twice in one alert         -> counted once
      8. one alert's guesses is a text, not a list -> stop with an error

    How scikit-learn wants its input (this is the new part):
      It does not take lists of names. It takes a table of 0 and 1: one row per alert,
      one column per type. A 1 means "this type is there". This is called "one-hot"
      (or "multi-label indicator") format. MultiLabelBinarizer builds that table.
    """
    # Rules 3, 4 and 8: stop loudly on bad input.
    _check_alerts(guesses, truths)

    # A missing truth (None) becomes an empty list (rule 5).
    truth_lists = [alert_truths or [] for alert_truths in truths]

    # The columns of the table: every type that appears in a true list (rules 1 and 6).
    types = sorted({one_type for alert_truths in truth_lists for one_type in alert_truths})
    if not types:
        raise ValueError("macro_f1 needs at least one true value in the truths.")

    # Tell the binarizer which columns to use, so both tables have the same columns.
    binarizer = MultiLabelBinarizer(classes=types)

    # Truth table: a 1 where the type is true for that alert.
    true_table = binarizer.fit_transform(truth_lists)

    # Guess table: the same columns. A guess that is not a true type anywhere ("" or a
    # type never true) has no column, so we drop it (rules 1 and 6). Repeats count once (rule 7).
    guess_table = binarizer.transform(
        [[guess for guess in alert_guesses if guess in types] for alert_guesses in guesses]
    )

    # average="macro": one F1 per column, then the plain average, each type counting equally.
    # zero_division=0: a type we never guess gets F1 = 0, not an error (rule 2).
    return float(f1_score(true_table, guess_table, average="macro", zero_division=0))




def pick_rows(alerts: list[dict], without_copies: bool = False, without_chemical: bool = False) -> list[int]:
    """The positions of the alerts to score on, in the same order as the input.

    Box 3 of 4. We do not delete anything from dev. We only pick which rows to score on.
    Use the same positions to cut the guesses and the true values, so they stay lined up:
        positions = pick_rows(dev, without_copies=True)
        kept_guesses = [guesses[i] for i in positions]

    Real example: dev alerts 12094 (Choking, not a copy), 12115 (Injuries, copy),
    12123 (Chemical, copy), 12095 (Chemical, not a copy) are positions 0 to 3.
      both switches off  -> [0, 1, 2, 3]   (the "All" view)
      without_copies     -> [0, 3]
      without_chemical   -> [0, 1]
      both on            -> [0]

    Rules we agreed:
      1. an alert with Chemical and another danger -> removed (Chemical anywhere counts)
      2. no alerts left (empty input or all removed) -> gives back []
      3. copy flag missing and without_copies is on  -> stop with an error
      4. risk_types missing and without_chemical is on -> treated as no dangers, so kept
    """
    # Step 1: start with an empty list of positions to keep.
    keep = []

    # Step 2: go through the alerts one by one. enumerate gives each alert its position 0, 1, 2...
    # Rule 2 needs no extra code: with no alerts the loop never runs, so we give back [].
    for position, alert in enumerate(alerts):

        # Step 3: skip copies, but only if the switch is on.
        if without_copies:
            is_copy = alert.get("same_words_in_library")
            # Rule 3: library rows have no such flag. A quiet default would keep copies in
            # the "without copies" view, so we stop and say which alert is the problem.
            if is_copy is None:
                raise ValueError(
                    f"alert at position {position} has no 'same_words_in_library' flag "
                    "(only dev and test rows have it)."
                )
            if is_copy:
                continue  # a copy: skip it and look at the next alert

        # Step 4: skip alerts that have Chemical anywhere in their true dangers.
        # Rule 4: "or []" turns a missing risk_types (None) into an empty list, so it is kept.
        # Rule 1: "in" looks at the whole list, so ["Chemical", "Choking"] is removed too.
        if without_chemical and "Chemical" in (alert.get("risk_types") or []):
            continue  # has Chemical: skip it

        # Step 5: the alert passed both checks, so we keep its position.
        keep.append(position)

    # Give back the list of positions (the same order as the input).
    return keep


def hit_rate(guesses: list[list[str]], truths: list[list[str] | None]) -> float:
    """The share of alerts where at least one guess is a true value (0 to 1).

    This joins ONE small function: it calls is_right for every alert and counts the Trues.
    Example: 3 alerts, 2 of them right -> 0.667.
    """
    # Same checks as macro_f1: not empty, same length, no plain text instead of a list.
    _check_alerts(guesses, truths)

    # Mark every alert with is_right. zip walks the two lists side by side (alert 0 with alert 0...).
    # True counts as 1 and False as 0, so sum() counts the right ones.
    right = sum(is_right(alert_guesses, alert_truths) for alert_guesses, alert_truths in zip(guesses, truths))

    # Right alerts divided by all alerts.
    return right / len(guesses)


# The four views of the scorecard: (without_copies, without_chemical) for each one.
# This is the only place that says what a view means, so every method gets the same four.
VIEWS = {
    "All": (False, False),
    "Without copies": (True, False),
    "Without Chemical": (False, True),
    "Without both": (True, True),
}


def scorecard(alerts: list[dict], danger_guesses: list[list[str]], law_guesses: list[list[str]]) -> pd.DataFrame:
    """One table that marks ONE method on the dev alerts, the same way for every method.

    alerts         = the dev alerts (each has risk_types, law_names, same_words_in_library)
    danger_guesses = the method's danger guesses, one list per alert, in the same order
    law_guesses    = the method's law guesses, one list per alert, in the same order

    Out: one row per view (All, Without copies, Without Chemical, Without both) with the
    number of rows, and the hit rate and macro-F1 for the danger and for the law.
    A view with no rows gets empty (NaN) scores, not a crash.
    """
    # Both guess lists must line up with the alerts: guess 5 belongs to alert 5.
    if len(danger_guesses) != len(alerts) or len(law_guesses) != len(alerts):
        raise ValueError(
            f"{len(alerts)} alerts but {len(danger_guesses)} danger guesses and {len(law_guesses)} law guesses."
        )

    # The true answers come from the alerts themselves (a missing list becomes an empty list).
    danger_truths = [alert.get("risk_types") or [] for alert in alerts]
    law_truths = [alert.get("law_names") or [] for alert in alerts]

    # We build one table row (a dictionary) per view, then turn the list of rows into a table.
    table_rows = []
    for view_name, (without_copies, without_chemical) in VIEWS.items():

        # Box 3: choose the positions of the alerts in this view.
        positions = pick_rows(alerts, without_copies=without_copies, without_chemical=without_chemical)

        # A view with no rows cannot be scored: leave the scores empty.
        if not positions:
            table_rows.append({"view": view_name, "rows": 0, "danger_hit_rate": float("nan"),
                               "danger_macro_f1": float("nan"), "law_hit_rate": float("nan"),
                               "law_macro_f1": float("nan")})
            continue

        # Cut all four lists with the SAME positions, so they stay lined up.
        kept_danger_guesses = [danger_guesses[i] for i in positions]
        kept_danger_truths = [danger_truths[i] for i in positions]
        kept_law_guesses = [law_guesses[i] for i in positions]
        kept_law_truths = [law_truths[i] for i in positions]

        # Boxes 1 and 2: mark the danger and the law with the same two measures.
        table_rows.append({
            "view": view_name,
            "rows": len(positions),
            "danger_hit_rate": hit_rate(kept_danger_guesses, kept_danger_truths),
            "danger_macro_f1": macro_f1(kept_danger_guesses, kept_danger_truths),
            "law_hit_rate": hit_rate(kept_law_guesses, kept_law_truths),
            "law_macro_f1": macro_f1(kept_law_guesses, kept_law_truths),
        })

    # Turn the list of rows into one table.
    return pd.DataFrame(table_rows)
