"""The 'What each column means' box shown under each table in the dashboard."""
import streamlit as st

TITLE = "What each column means and how it is calculated"


def column_guide(rows: list[tuple[str, str, str]], example: str = "") -> None:
    """rows = (column, meaning, calculation). example = one worked line using numbers from the table above."""
    lines = ["| Column | What it means | How it is calculated |", "|---|---|---|"]
    lines += [f"| **{name}** | {meaning} | {how} |" for name, meaning, how in rows]
    with st.expander(TITLE):
        st.markdown("\n".join(lines))
        if example:
            st.markdown(f"**Example from this table:** {example}")
