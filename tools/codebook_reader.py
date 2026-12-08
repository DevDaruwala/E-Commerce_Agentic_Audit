"""Reading-pass editor for reports/codebook_sample_dev50.csv.

Run:  streamlit run tools/codebook_reader.py
Shows one alert at a time. Every Save writes straight back to the CSV.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

CSV = Path(__file__).resolve().parent.parent / "reports" / "codebook_sample_dev50.csv"
NEW_COLS = ["clue_words", "clue_in_description", "cause_phrase", "confused_with"]
CLUE_OPTIONS = ["", "yes", "partly", "no"]

st.set_page_config(page_title="Codebook reading pass", layout="wide")


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV, dtype=str).fillna("")
    for c in NEW_COLS:
        if c not in df.columns:
            df[c] = ""
    return df


def save(df: pd.DataFrame) -> None:
    tmp = CSV.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(CSV)  # atomic: a crash never leaves a half-written file


df = load()
labels = sorted({t.strip() for s in df["risk_types"] for t in s.replace(",", ";").split(";") if t.strip()} | {"Other"})
done = (df["clue_in_description"] != "") & (df["cause_phrase"] != "")

if "i" not in st.session_state:
    todo = df.index[~done]
    st.session_state.i = int(todo[0]) if len(todo) else 0

# ---- sidebar: progress + jump ----
with st.sidebar:
    st.header("Progress")
    st.progress(float(done.mean()), text=f"{int(done.sum())} / {len(df)} done")
    pick = st.selectbox(
        "Jump to row",
        range(len(df)),
        index=st.session_state.i,
        format_func=lambda k: f"{'✅' if done[k] else '⬜'} {k + 1}. {df.at[k, 'product'][:28]}",
    )
    if pick != st.session_state.i:
        st.session_state.i = pick
        st.rerun()
    if st.button("Next unfinished"):
        todo = df.index[~done]
        if len(todo):
            st.session_state.i = int(todo[0])
            st.rerun()

i = st.session_state.i
row = df.loc[i]
st.title(f"Alert {i + 1} of {len(df)}  ·  index {row['index']}")

# ---- what you read ----
left, right = st.columns(2)
with left:
    st.subheader("What the model will see")
    st.markdown(f"**Category:** {row['category']}  \n**Product:** {row['product']}")
    st.info(row["description"])
    st.caption(f"is_thin = {row['is_thin']}  ·  same_words_in_library = {row['same_words_in_library']}")
with right:
    st.subheader("The answer key (inspector)")
    st.markdown(f"**Dangers:** {row['risk_types']}  \n**Laws:** {row['law_names']}")
    st.success(row["risk_description"])

# ---- what you write ----
st.divider()
st.subheader("Your reading")
with st.form(f"f{i}"):
    clue_words = st.text_input(
        "clue_words — exact words in the DESCRIPTION that point to the danger (empty if none)",
        row["clue_words"],
        placeholder="e.g. glued-on eyes",
    )
    clue = st.radio(
        "clue_in_description — does the description contain a clue?",
        CLUE_OPTIONS[1:],
        index=CLUE_OPTIONS[1:].index(row["clue_in_description"]) if row["clue_in_description"] else None,
        horizontal=True,
    )
    cause = st.text_input(
        "cause_phrase — the inspector's cause, in a few words",
        row["cause_phrase"],
        placeholder="e.g. small parts detach",
    )
    confused = st.multiselect(
        "confused_with — labels it could be mistaken for",
        labels,
        default=[x for x in row["confused_with"].split(";") if x in labels],
    )
    notes = st.text_area("my_notes (free)", row["my_notes"], height=80)
    c1, c2, c3 = st.columns(3)
    back = c1.form_submit_button("⬅ Save & back")
    stay = c2.form_submit_button("💾 Save")
    nxt = c3.form_submit_button("Save & next ➡", type="primary")

if back or stay or nxt:
    if not clue:
        st.error("Pick yes / partly / no for clue_in_description.")
    else:
        df.loc[i, NEW_COLS + ["my_notes"]] = [clue_words, clue, cause, ";".join(confused), notes]
        save(df)
        st.toast("Saved ✔")
        if nxt:
            st.session_state.i = min(i + 1, len(df) - 1)
        elif back:
            st.session_state.i = max(i - 1, 0)
        st.rerun()
