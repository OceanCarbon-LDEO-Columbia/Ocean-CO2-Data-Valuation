"""Streamlit interface for single-model and ensemble biome maps."""
from io import BytesIO
import re
from threading import RLock

import streamlit as st

from valuation_summary import dashboard_figure, dashboard_table


@st.cache_resource
def _render_lock():
    return RLock()


@st.cache_data(max_entries=24, show_spinner="Drawing biome maps...")
def render(table, title, targets):
    with _render_lock():
        figure = dashboard_figure(table, title, targets)
        output = BytesIO()
        figure.savefig(output, format="png", dpi=160, facecolor="white")
        return output.getvalue()


def show_maps(runs, shapley, settings_for):
    st.subheader("Biome valuation maps")
    if runs.empty:
        st.info("No matching full-record runs. Try another error weighting.")
        return
    st.caption("Choose By ocean area for global results or Unweighted for regional results in the sidebar.")
    left, right = st.columns(2)
    task = left.selectbox("Map target", sorted(runs.task_plain.unique()), key="map_target")
    subset = runs[runs.task_plain == task]
    labels = list(subset.label)
    all_models = "Across models"
    if len(labels) > 1 and not subset.model.duplicated().any():
        labels.insert(0, all_models)
    choice = right.selectbox("Map view", labels, key="map_view")
    if choice != all_models:
        subset = subset[subset.label == choice]
    values = {}
    for _, row in subset.iterrows():
        result = shapley(row.folder, *settings_for(row))
        values[row.model] = result.set_index("code").value
    region = subset.iloc[0].task
    targets = [int(n) for n in re.findall(r"\d+", region)] if region.startswith("biome") else []
    name = f"{len(values)} models" if choice == all_models else subset.iloc[0].model
    orders, minimum = settings_for(subset.iloc[0])
    title = f"{task} | {name} | Minimum {minimum}"
    try:
        table = dashboard_table(values)
        png = render(table, title, targets)
    except (ValueError, ImportError, OSError) as exc:
        st.warning(f"Unable to draw this map. {exc}")
        return
    st.image(png, width="stretch")
    st.markdown("**How to read the maps.** Each source biome gets its Shapley value divided by "
                "that model’s largest positive contribution. A value of 1 marks the strongest "
                "positive source. Negative values indicate higher reconstruction error on average.")
    if len(values) > 1:
        st.caption("The left panel averages normalized values. The right shows their sample standard "
                   "deviation across models. The table counts available models per biome.")
    st.caption(("Yellow outlines the evaluation target. " if targets else "") +
               "Gray marks land or missing values. Pacific equatorial biomes 5 and 6 share a source. "
               "These normalized values differ from percentage shares in the comparison tab.")
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", f"{region}_{name}_min{minimum}_{orders}orders")
    a, b = st.columns(2)
    a.download_button("Download map (PNG)", png, f"{stem}.png", "image/png")
    b.download_button("Download map values (CSV)", table.to_csv(index=False), f"{stem}.csv", "text/csv")
    with st.expander("View map values"):
        st.dataframe(table, hide_index=True, width="stretch")
