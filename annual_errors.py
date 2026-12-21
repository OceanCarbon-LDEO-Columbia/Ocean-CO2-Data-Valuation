"""Year-by-year tab: reconstruction error in each evaluation year, 2008 to 2023.

Reads Results/min0_annual_endpoints.csv, written on LEAP from the minimum size 0 runs. Each row is one climate model, target
and year, with the error of the model trained on every biome (rmse) and the error of guessing the training
average everywhere (baseline_rmse). It holds no biome-level Shapley values.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from column_guide import column_guide

LINE, MODEL_LINE = "#2a78d6", "#8a8984"
TARGETS = {"biomes_all": "Whole ocean (all biomes)", "biome11": "North Atlantic subtropics (biome 11)",
           "biome16": "Southern Ocean subpolar (biome 16)"}
MEASURES = {
    "Error (RMSE)": ("rmse", "RMSE (µatm)", "Lower is better. This is the main measure."),
    "Bias": ("bias", "Bias, estimate minus truth (µatm)",
             "Below zero means the estimate is too low on average."),
    "Error removed vs guessing the average": (
        "improvement", "Error removed (µatm)",
        "The comparison is one fixed guess, the average of the training data, and that guess fits later years "
        "less well. A rising line does not mean the ship data became more valuable."),
}


@st.cache_data(show_spinner=False)
def load_annual(path: str, modified: float) -> pd.DataFrame:
    """`modified` is part of the cache key, so a new file is picked up without clearing the cache."""
    return pd.read_csv(path)


def trend_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Least-squares slope per climate model, in µatm per decade, with first and last year."""
    rows = []
    for model, g in df.groupby("model"):
        g = g.sort_values("year")
        slope, start = np.polyfit(g["year"], g[col], 1)
        rows.append({"Climate model": model, "Trend (µatm per decade)": 10 * slope,
                     str(g["year"].iloc[0]): g[col].iloc[0], str(g["year"].iloc[-1]): g[col].iloc[-1],
                     "Usual year-to-year wobble (µatm)": (g[col] - (slope * g["year"] + start)).std(ddof=2)})
    return pd.DataFrame(rows)


def show_annual(results_dir: str) -> None:
    st.subheader("Error in each year")
    path = Path(results_dir) / "min0_annual_endpoints.csv"
    if not path.exists():
        st.info("No year-by-year results found. Put min0_annual_endpoints.csv in the Shapley "
                "results folder.")
        return
    data = load_annual(str(path), path.stat().st_mtime)
    st.markdown("How good is the CO2 estimate in each year, using ship data from every biome? The model is "
                "trained once on all years, then its error is measured separately for each year.")
    left, right = st.columns(2)
    target = left.selectbox("Target region", [t for t in TARGETS if t in set(data["target"])],
                            format_func=TARGETS.get, key="annual_target")
    measure = right.selectbox("Measure", list(MEASURES), key="annual_measure")
    col, axis_title, note = MEASURES[measure]
    df = data[data["target"] == target]
    average_all = "All models (average)"
    model = st.selectbox("Climate model", [average_all] + sorted(df["model"].unique()), key="annual_model",
                         help="Show the average over the climate models, or one climate model on its own.")
    single = model != average_all
    mean = df.groupby("year")[col].agg(["mean", "min", "max"]).reset_index()
    trends = trend_table(df, col)
    slopes = trends["Trend (µatm per decade)"]
    n_models, first, last = len(trends), mean.iloc[0], mean.iloc[-1]
    shown = mean
    if single:
        shown = df[df["model"] == model].rename(columns={col: "mean"})[["year", "mean"]].sort_values("year")
        first, last = shown.iloc[0], shown.iloc[-1]
    word_avg = "" if single else ", average"
    own = trends.set_index("Climate model").loc[model] if single else None

    a, b, c = st.columns(3)
    a.metric(f"{int(first['year'])}{word_avg}", f"{first['mean']:.2f} µatm")
    b.metric(f"{int(last['year'])}{word_avg}", f"{last['mean']:.2f} µatm")
    slope = own["Trend (µatm per decade)"] if single else slopes.mean()
    c.metric(f"Trend per decade{word_avg}", f"{round(slope, 2) + 0.0:+.2f} µatm",
             help="Straight-line fit through every year." if single else
                  f"Straight-line fit per climate model, then averaged. Range {slopes.min():+.2f} to {slopes.max():+.2f}.")
    up = int((slopes > 0).sum())
    word, count = ("upward", up) if up * 2 >= n_models else ("downward", n_models - up)
    if single:
        st.markdown(f"**In short:** in {model} the measure changes by {round(slope, 2) + 0.0:+.2f} µatm per decade, and a "
                    f"typical year sits {own['Usual year-to-year wobble (µatm)']:.2f} µatm from that line. {note}")
    else:
        st.markdown(f"**In short:** the trend is {word} in {count} of {n_models} climate models. {note}")

    x = alt.X("year:Q", title="Evaluation year",
              axis=alt.Axis(format="d", values=list(range(int(first["year"]), int(last["year"]) + 1, 3))),
              scale=alt.Scale(domain=[int(first["year"]), int(last["year"])]))
    y_scale = alt.Scale(zero=col != "rmse")
    band = alt.Chart(mean).mark_area(opacity=0.15, color=LINE).encode(
        x=x, y=alt.Y("min:Q", title=axis_title, scale=y_scale), y2="max:Q")
    models = alt.Chart(df).mark_line(strokeWidth=1, opacity=0.7, color=MODEL_LINE).encode(
        x=x, y=alt.Y(f"{col}:Q", scale=y_scale), detail="model:N",
        tooltip=[alt.Tooltip("model", title="Climate model"), alt.Tooltip("year", title="Year", format="d"),
                 alt.Tooltip(col, title=axis_title, format=".2f")])
    average = alt.Chart(shown).mark_line(strokeWidth=3, color=LINE, point=alt.OverlayMarkDef(size=60, color=LINE)).encode(
        x=x, y=alt.Y("mean:Q", scale=y_scale),
        tooltip=[alt.Tooltip("year", title="Year", format="d"),
                 alt.Tooltip("mean", title=model if single else "Average", format=".2f")]
                + ([] if single else [alt.Tooltip("min", title="Lowest model", format=".2f"),
                                      alt.Tooltip("max", title="Highest model", format=".2f")]))
    layers = [band, models, average]
    if col == "bias":
        layers.append(alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MODEL_LINE).encode(y="y:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=340), width="stretch")
    st.caption(("Each grid cell counts by its ocean area. " if target == "biomes_all" else
                "Every grid cell counts the same. ")
               + "Measured on cells ships did not visit. The sidebar settings do not change this tab.")
    with st.expander("How to read this"):
        st.markdown(f"- **Thick blue line** = {model if single else 'average across climate models'}. **Shading** = lowest to highest model. "
                    "**Thin gray lines** = each climate model (hover for its name).\n"
                    + ("- The vertical axis does not start at zero, so small changes look larger.\n" if col == "rmse" else "")
                    + "- This is the error of the whole estimate in each year. It does not say how much each biome "
                      "contributed in that year.")

    st.subheader("Trend in each climate model")
    st.dataframe(trends.round(2), hide_index=True, width="stretch")
    st.caption("Trend = slope of a straight line through the 16 years. Wobble = typical distance of a year from that "
               "line. A trend that is small next to the wobble should not be read as a real change.")
    y0, y1 = str(int(first["year"])), str(int(last["year"]))
    t0 = trends.iloc[0]
    column_guide([
        ("Climate model", "The simulated ocean, with its member number.", "One row per model."),
        ("Trend (µatm per decade)", "How fast the measure changes over time. Above 0 = rising.",
         "Slope of the best-fit straight line through all the years, times 10."),
        (f"{y0}, {y1}", f"The {axis_title} in the first and last year.", {
            "rmse": "RMSE on that year's cells only.",
            "bias": "Average of estimate minus truth on that year's cells.",
            "improvement": "Error of guessing the training average minus error of the model, on that year's cells."}[col]),
        ("Usual year-to-year wobble (µatm)", "How far a typical year sits from the straight line.",
         "Standard deviation of the distances from the line."),
    ], f"{t0['Climate model']} goes from {t0[y0]:.2f} to {t0[y1]:.2f} µatm, a trend of "
       f"{round(t0['Trend (µatm per decade)'], 2) + 0.0:+.2f} per decade with a wobble of {t0['Usual year-to-year wobble (µatm)']:.2f}. "
       "The trend uses every year, so it can differ from the change between the first and last year.")
    with st.expander("Every value"):
        st.dataframe(df.pivot(index="year", columns="model", values=col).round(2), width="stretch")
    st.download_button("Download these values (CSV)", df.to_csv(index=False), file_name=f"yearly_{target}.csv")
