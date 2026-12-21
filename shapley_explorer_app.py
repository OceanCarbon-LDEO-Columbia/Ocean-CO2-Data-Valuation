"""
Ocean data value explorer (Streamlit).

Plain-language dashboard for two kinds of results:
  1. Shapley runs (data_valuation_v2/v3, approximate mode): how much each biome's data
     improves the reconstruction of a target region. Values are recomputed instantly from
     the saved coalition scores, so the "advanced" sliders need no retraining.
  2. Withholding runs (withholding_experiment.py): how much worse the reconstruction gets
     when the most recent N years of data are missing, for one region or everywhere.

Run locally:
  streamlit run shapley_explorer_app.py -- --results Results --withholding Withholding
On the LEAP hub (then open https://leap.2i2c.cloud/user/<username>/proxy/8501/):
  streamlit run shapley_explorer_app.py --server.port 8501 --server.headless true \
      --server.enableCORS false --server.enableXsrfProtection false \
      -- --results Results --withholding Withholding
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from annual_errors import show_annual
from biome_maps import show_maps
from column_guide import column_guide

HELPS, HURTS, UNCLEAR, AXIS = "#2a78d6", "#eb6834", "#a8a69f", "#c3c2b7"

# Time coverage of the pipeline (data_valuation_v3_XGB*.py): climate model inputs are monthly,
# 1x1 degree, Feb 1982 to Dec 2023; the task (evaluation) set is post-2008 rows of the target region,
# with the SOCAT-sampled training cells removed (--exclude-train-from-task, on by default).
DATA_START, DATA_END, TASK_START = "Feb 1982", "Dec 2023", "Jan 2008"


def dates_panel(rows: list[tuple[str, str, str]]) -> None:
    """Small table: what data, which months, which grid cells."""
    st.markdown("| | Months | Grid cells |\n|---|---|---|\n"
                + "\n".join(f"| **{a}** | {b} | {c} |" for a, b, c in rows))

st.set_page_config(page_title="Ocean data value explorer", layout="wide", page_icon="🌊")


def cli_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="Results")
    ap.add_argument("--withholding", default="Withholding")
    args, _ = ap.parse_known_args(sys.argv[1:])
    return args


# ---------------------------------------------------------------------------
# Names: short biome codes -> plain names (covers both naming schemes in use)
# ---------------------------------------------------------------------------

BIOMES = {  # Fay & McKinley (2014) biome number: (code, plain name)
    1: ("NP ICE", "North Pacific ice"), 2: ("NP SPSS", "North Pacific subpolar"),
    3: ("NP STSS", "North Pacific transition zone"), 4: ("NP STPS", "North Pacific subtropical gyre"),
    5: ("Pac EQU", "Equatorial Pacific (west)"), 6: ("Pac EQU", "Equatorial Pacific (east)"),
    7: ("SP STPS", "South Pacific subtropical gyre"), 8: ("NA ICE", "North Atlantic ice"),
    9: ("NA SPSS", "North Atlantic subpolar"), 10: ("NA STSS", "North Atlantic transition zone"),
    11: ("NA STPS", "North Atlantic subtropical gyre"), 12: ("Atl EQU", "Equatorial Atlantic"),
    13: ("SA STPS", "South Atlantic subtropical gyre"), 14: ("IND", "Indian Ocean subtropical gyre"),
    15: ("SO STSS", "Southern Ocean subtropical band"), 16: ("SO SPSS", "Southern Ocean subpolar"),
    17: ("SO ICE", "Southern Ocean ice"),
}
PLAIN = {code: name for code, name in BIOMES.values()}
PLAIN.update({"Pac EQU": "Equatorial Pacific"})
PLAIN.update({  # naming used in the older testbed files and the withholding experiment
    "NA SP": PLAIN["NA SPSS"], "NA SS": PLAIN["NA STSS"], "NA ST": PLAIN["NA STPS"],
    "ATL EQ": PLAIN["Atl EQU"], "SA ST": PLAIN["SA STPS"], "NP SP": PLAIN["NP SPSS"],
    "NP SS": PLAIN["NP STSS"], "NP ST": PLAIN["NP STPS"], "PAC EQ": "Equatorial Pacific",
    "SP ST": PLAIN["SP STPS"], "SO SS": PLAIN["SO STSS"], "SO SP": PLAIN["SO SPSS"],
    "Indian": "Indian Ocean", "Arctic": "Arctic Ocean", "global": "Whole ocean",
})


def plain(code: str) -> str:
    return f"{PLAIN[code]} ({code})" if code in PLAIN else code


def plain_task(task: str) -> str:
    """'biome_16' -> 'Southern Ocean subpolar (biome 16)'; 'all_biomes' -> 'Whole ocean (all biomes)'."""
    if task in ("all_biomes", "all_regions"):
        return "Whole ocean (all biomes)"
    nums = [int(x) for x in re.findall(r"\d+", task)] if task.startswith("biome") else []
    if len(nums) == 1 and nums[0] in BIOMES:
        return f"{BIOMES[nums[0]][1]} (biome {nums[0]})"
    if nums:
        return "Biomes " + ", ".join(map(str, nums))
    return task


GLOSSARY = {
    "Reconstruction": "A machine-learning estimate of surface ocean CO2 everywhere, built from the "
                      "places and months where ships actually measured it.",
    "Climate model (testbed)": "A simulated ocean (e.g. CESM2, MPI) where the true CO2 is known everywhere, "
                               "so we can measure exactly how wrong a reconstruction is. Each model is a "
                               "different, plausible version of the ocean.",
    "Biome": "One of 17 ocean regions with similar conditions (temperature, plankton, mixing), "
             "e.g. 'North Atlantic subtropical gyre'.",
    "Task": "The region we are trying to reconstruct well, e.g. biome 16. Values always answer: "
            "'how useful is this data for reconstructing the task region?'",
    "Source": "A block of training data, here all ship measurements from one biome.",
    "Error (RMSE, µatm)": "How far the reconstruction is from the truth on average, in µatm (the unit of "
                          "CO2 pressure in seawater). Lower is better. Ocean CO2 is around 370 µatm, so an "
                          "error of 4 is about 1%.",
    "Value (Shapley value)": "How much a biome's data lowers the error on the task, in µatm, averaged fairly "
                             "over many combinations of the other biomes. Positive = helps, negative = "
                             "makes the reconstruction worse.",
    "Uncertainty bar": "The range the value would likely fall in (95%) if we had sampled different "
                       "combinations. If the bar crosses zero, the data may be worth nothing.",
    "Combinations (permutations)": "The value is averaged over random orders of adding biomes. More orders "
                                   "= steadier numbers. The runs use 200.",
    "Minimum combination size": "Only count a biome's contribution when it joins at least this many other "
                                "biomes. The original runs use 5, which ignores cases with almost no data. The December "
                                "2026 runs use 0, so every biome gets credit in every order.",
    "Normalizing": "Rescaling each model's values so models with larger overall errors do not dominate the "
                   "average. 'Share of total' divides by the sum of the absolute values.",
    "Spread across models": "How much the climate models disagree (standard deviation). A small spread "
                            "means the result holds in every simulated ocean.",
    "Years withheld (N)": "In the 'Missing recent data' tab: pretend the last N years of measurements were "
                          "never collected, retrain, and see how much worse the reconstruction gets.",
}


def glossary(*terms: str) -> None:
    with st.expander("Definitions"):
        for t in terms:
            st.markdown(f"**{t}:** {GLOSSARY[t]}")


# ---------------------------------------------------------------------------
# Loading Shapley runs
# ---------------------------------------------------------------------------

def parse_label(meta: dict, folder: str) -> tuple[str, str, str]:
    notes = str(meta.get("notes", ""))
    if "merged pipeline:" in notes:
        parts = [p.strip() for p in notes.split("merged pipeline:")[1].split("/")]
        if len(parts) >= 3:
            return parts[0], parts[1], parts[2]
    return folder, "", folder


@st.cache_data(show_spinner=False)
def discover_runs(results_dir: str) -> pd.DataFrame:
    rows = []
    for d in sorted(Path(results_dir).glob("*")):
        if (d / "approx_meta.json").exists() and (d / "approx_scores.npz").exists():
            meta = json.loads((d / "approx_meta.json").read_text().replace("NaN", "null"))
            model, member, task = parse_label(meta, d.name)
            rows.append(dict(folder=str(d), name=d.name, model=model, member=member, task=task,
                             task_plain=plain_task(task), n_sources=meta["n_sources"],
                             n_permutations=meta["n_permutations"], seed=meta["seed"],
                             min_size=int(meta.get("min_coalition_size") or 0),
                             weighted="area_weighted" in str(meta.get("metric", "")),
                             baseline=-float(meta.get("baseline_v_empty") or np.nan)))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["label"] = df["model"] + " · " + df["task_plain"]
    return df


@st.cache_data(show_spinner=False)
def load_run(folder: str):
    meta = json.loads((Path(folder) / "approx_meta.json").read_text().replace("NaN", "null"))
    z = np.load(Path(folder) / "approx_scores.npz")
    lookup = {int(m): float(s) for m, s in zip(z["masks"], z["scores"])}
    rng = np.random.default_rng(int(meta["seed"]))
    perms = np.array([rng.permutation(int(meta["n_sources"])) for _ in range(int(meta["n_permutations"]))])
    return meta, lookup, perms


@st.cache_data(show_spinner=False)
def shapley(folder: str, n_perm: int, min_size: int) -> pd.DataFrame:
    """Same arithmetic as the pipeline's approximate_shapley_permutations."""
    meta, lookup, perms = load_run(folder)
    names = list(meta["source_names"])
    margs = [[] for _ in names]
    for order in perms[:n_perm]:
        mask, cur = 0, lookup[0]
        for j, i in enumerate(order):
            mask |= 1 << int(i)
            if j + 1 >= min_size:
                nxt = lookup[mask]
                if j >= min_size:
                    margs[int(i)].append(nxt - cur)
                cur = nxt
    rows = []
    for k, name in enumerate(names):
        m = np.array(margs[k])
        val = m.mean() if len(m) else np.nan
        se = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.nan
        rows.append(dict(code=name, value=val, low=val - 1.96 * se, high=val + 1.96 * se, times=len(m)))
    df = pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)
    df["biome"] = df["code"].map(plain)
    df["verdict"] = np.where(df["low"] > 0, "Helps", np.where(df["high"] < 0, "Hurts", "Unclear (could be zero)"))
    return df


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

VERDICT_SCALE = alt.Scale(domain=["Helps", "Hurts", "Unclear (could be zero)"], range=[HELPS, HURTS, UNCLEAR])


def value_chart(df: pd.DataFrame, value: str, low: str | None, high: str | None, x_title: str,
                tooltip_cols: list[tuple[str, str]], color_by_verdict: bool = True):
    order = df["biome"].tolist()
    base = alt.Chart(df).encode(y=alt.Y("biome:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)))
    tips = [alt.Tooltip(c, title=t, format=".2f") if df[c].dtype.kind == "f" else alt.Tooltip(c, title=t)
            for c, t in tooltip_cols]
    color = (alt.Color("verdict:N", scale=VERDICT_SCALE, legend=alt.Legend(title=None, orient="top"))
             if color_by_verdict else alt.value(HELPS))
    bars = base.mark_bar(cornerRadius=2, height=16).encode(x=alt.X(f"{value}:Q", title=x_title), color=color,
                                                           tooltip=tips)
    layers = [bars, alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS).encode(x="x:Q")]
    if low and high:
        layers.append(base.mark_rule(color="#52514e", strokeWidth=1.5).encode(x=f"{low}:Q", x2=f"{high}:Q",
                                                                               tooltip=tips))
    return alt.layer(*layers).properties(height=28 * len(df) + 40)


def how_to_read(text: str) -> None:
    with st.expander("How to read this", expanded=False):
        st.markdown(text)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Withholding runs from the v3 pipeline (data_valuation_v3_XGB_withhold.py --withhold-years N)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def discover_withhold(results_dir: str) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(results_dir).glob("*/withhold_summary.json")):
        d = json.loads(f.read_text())
        n = int(d["withhold_years"])
        is_alt = d.get("window_design") == "alternate"  # e.g. 2019, 2021, 2023 (other years stay in the base)
        rows.append(dict(folder=str(f.parent), model=d.get("model", "?"), member=d.get("member", ""),
                         task=d.get("task", "?"), task_plain=plain_task(d.get("task", "?")),
                         is_alt=is_alt, wkey=n + (0.5 if is_alt else 0.0),
                         wlabel=(f"{n} years, every other year" if is_alt else f"{n} year" + ("s" if n > 1 else "")),
                         wshort=f"{n}y alt" if is_alt else f"{n}y",
                         N=n, period=d["withheld_period"], base_rmse=d["rmse_base_only"],
                         all_rmse=d["rmse_all_data"], gain=d["rmse_improvement_from_recent_data"],
                         weighted=bool(d.get("area_weighted", False)), n_task=d.get("n_task_rows")))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def withhold_values(folder: str) -> pd.DataFrame:
    """Each biome's value with a 95% interval, rebuilt from the run's saved coalition scores
    (same permutations as fixed_base_shapley). Falls back to the summary values without
    intervals if the scores cannot be matched."""
    d = json.loads((Path(folder) / "withhold_summary.json").read_text())
    vals = d["values"]
    metas = sorted(Path(folder).glob("fixed_base_meta_*.json"))
    df = pd.DataFrame({"code": list(vals), "value": list(vals.values())})
    df["low"], df["high"] = np.nan, np.nan
    try:
        meta = json.loads(metas[0].read_text())
        base = meta["base_group"]
        names = sorted(list(vals) + base)
        base_idx = {names.index(b) for b in base}
        players = [i for i in range(len(names)) if i not in base_idx]
        z = np.load(Path(folder) / "approx_scores.npz")
        lookup = {int(m): float(v) for m, v in zip(z["masks"], z["scores"])}
        base_mask = sum(1 << i for i in base_idx)
        if meta["method"].endswith("approx"):
            rng = np.random.default_rng(int(meta["seed"]))
            perms = [rng.permutation(len(players)) for _ in range(int(meta["n_permutations"]))]
            marg = {names[p]: [] for p in players}
            for perm in perms:
                m, prev = base_mask, lookup[base_mask]
                for j in perm:
                    m |= 1 << players[int(j)]
                    marg[names[players[int(j)]]].append(lookup[m] - prev)
                    prev = lookup[m]
            mean = {k: float(np.mean(v)) for k, v in marg.items()}
            if max(abs(mean[k] - vals[k]) for k in vals) < 1e-6:  # same permutations as the run
                se = {k: float(np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in marg.items()}
                df["low"] = df["code"].map(lambda k: vals[k] - 1.96 * se[k])
                df["high"] = df["code"].map(lambda k: vals[k] + 1.96 * se[k])
        else:  # exact values have no sampling uncertainty
            df["low"], df["high"] = df["value"], df["value"]
    except Exception:
        pass
    df["biome"] = df["code"].map(plain)
    has_ci = df["low"].notna()
    df["verdict"] = np.where(~has_ci, np.where(df["value"] >= 0, "Helps", "Hurts"),
                             np.where(df["low"] > 0, "Helps", np.where(df["high"] < 0, "Hurts",
                                                                        "Unclear (could be zero)")))
    return df.sort_values("value", ascending=False).reset_index(drop=True)


def window_text(row) -> tuple[str, str]:
    """(always-in-training months, valued months) for a withholding run, consecutive or every other year."""
    p = str(row["period"])
    if row["is_alt"]:
        yrs = p.replace(",", ", ")
        return f"{DATA_START} to {DATA_END}, except {yrs}", yrs
    first, last = int(p[:4]), p.split("-")[-1]
    return f"{DATA_START} to Dec {first - 1}", f"Jan {first} to Dec {last}"


def average_over_models(rows: pd.DataFrame) -> pd.DataFrame:
    """Each biome's value averaged over climate models (one run per model). low/high = lowest/highest
    model. Verdict: Helps/Hurts only if every model agrees on the sign."""
    parts = []
    for r in rows.itertuples():
        v = withhold_values(r.folder)
        s_abs = v["value"].abs().sum()
        parts.append(v.assign(model=r.model, share=v["value"] / s_abs if s_abs else np.nan))
    P = pd.concat(parts)
    df = P.groupby(["code", "biome"]).agg(value=("value", "mean"), low=("value", "min"), high=("value", "max"),
                                          share=("share", "mean"), models=("model", "nunique")).reset_index()
    df["verdict"] = np.where(df["low"] > 0, "Helps", np.where(df["high"] < 0, "Hurts", "Unclear (could be zero)"))
    return df.sort_values("value", ascending=False).reset_index(drop=True)


SEASONS = {  # folder name -> plain label (Southern Hemisphere seasons)
    "winter_south30": "Winter (Jun to Aug), south of 30°S",
    "spring_south30": "Spring (Sep to Nov), south of 30°S",
    "summer_south30": "Summer (Dec to Feb), south of 30°S",
    "autumn_south30": "Autumn (Mar to May), south of 30°S",
    "winter_south0": "Winter (Jun to Aug), south of the equator",
    "summer_south0": "Summer (Dec to Feb), south of the equator",
}


@st.cache_data(show_spinner=False, ttl=600)
def discover_seasons(results_dir: str) -> pd.DataFrame:
    """Season removal runs (winter_ablation.py): retrain without one season's data in the south and
    compare the error with the full model and with random removals of the same size."""
    parts = []
    for f in Path(results_dir).glob("winter_ablation_areaw/*/summary.csv"):
        parts.append(pd.read_csv(f, dtype={"window": str}).assign(config="winter_south30"))
    for f in Path(results_dir).glob("season_ablation_areaw/*/*/summary.csv"):
        parts.append(pd.read_csv(f, dtype={"window": str}).assign(config=f.parent.parent.name))
    if not parts:
        return pd.DataFrame()
    S = pd.concat(parts, ignore_index=True)
    S["removed"] = S["variant"].str.extract(r"_(recent1|recent3|all)$")[0].map(
        {"recent1": "Last year", "recent3": "Last 3 years", "all": "All years"})

    def span(w: str) -> str:
        if "-" not in str(w):
            return "Last year"
        a, b = (int(x) for x in str(w).split("-"))
        return "Last 3 years" if b - a == 2 else "All years"

    S = S[S["removed"] == S["window"].map(span)].copy()  # score each removal on the years it removed
    S["cells_kind"] = np.where(S["cells"] == "all_cells", "all", "season")
    S["season"] = S["config"].map(SEASONS).fillna(S["config"])
    return S


def older_testbed_section() -> None:
    wdir = Path(withholding_dir)
    fB, fA = wdir / "partB_withholding_deltas.csv", wdir / "partA_error_by_year.csv"
    if not fB.exists():
        st.info(f"No missing-data results found in '{withholding_dir}'. Put partB_withholding_deltas.csv and "
                "partA_error_by_year.csv from withholding_experiment.py there.")
    else:
        B = pd.read_csv(fB)
        st.caption("Results from the earlier withholding experiment on the older testbed files (13 biomes). "
                   "The version built into Amanda's v3 pipeline is in progress.")
        years = sorted(B["window_years"].unique())
        N = st.radio("Years missing (older test)", key="old_n", options=[int(y) for y in years], index=len(years) - 1,
                     horizontal=True, format_func=lambda y: f"{y} year" + ("s" if y > 1 else ""),
                     help="Pretend the last N years of measurements were never collected. Other values of N "
                          "need a new run: withholding_experiment.py --windows 1,2,3,4,5")
        st.subheader(f"If one region goes {N} year{'s' if N > 1 else ''} without new measurements")
        loc = B[(B["window_years"] == N) & (B["target"] == B["withheld"])].copy()
        loc["biome"] = loc["withheld"].map(plain)
        loc["low"], loc["high"] = loc["delta_rmse"] - loc["delta_sd"], loc["delta_rmse"] + loc["delta_sd"]
        loc["verdict"] = np.where(loc["low"] > 0, "Hurts", "Unclear (could be zero)")
        loc = loc.sort_values("delta_rmse", ascending=False)
        g = B[(B["window_years"] == N) & (B["target"] == "global")]
        top = loc.iloc[0]
        st.markdown(
            f"**In short:** skipping **{top['biome']}** for {N} year{'s' if N > 1 else ''} hurts most: its own "
            f"error rises by **{top['delta_rmse']:.1f} µatm** (from {top['rmse_full']:.1f} to "
            f"{top['rmse_withheld']:.1f}). Skipping any single region changes the whole-ocean error by at most "
            f"{g['delta_rmse'].abs().max():.1f} µatm, because the other regions still show the rising-CO2 trend.")
        chart = alt.Chart(loc).encode(y=alt.Y("biome:N", sort=loc["biome"].tolist(), title=None,
                                              axis=alt.Axis(labelLimit=320)))
        tips = [alt.Tooltip("biome", title="Region"), alt.Tooltip("delta_rmse", title="Error rise (µatm)", format=".2f"),
                alt.Tooltip("rmse_full", title="Error with data", format=".2f"),
                alt.Tooltip("rmse_withheld", title="Error without", format=".2f"),
                alt.Tooltip("delta_sd", title="Spread across seeds", format=".2f")]
        bars = chart.mark_bar(cornerRadius=2, height=16).encode(
            x=alt.X("delta_rmse:Q", title=f"Rise in that region's own error after {N} year(s) without its data (µatm)"),
            color=alt.Color("verdict:N", scale=alt.Scale(domain=["Hurts", "Unclear (could be zero)"],
                                                         range=[HURTS, UNCLEAR]),
                            legend=alt.Legend(title=None, orient="top")), tooltip=tips)
        rule = chart.mark_rule(color="#52514e", strokeWidth=1.5).encode(x="low:Q", x2="high:Q", tooltip=tips)
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS).encode(x="x:Q")
        st.altair_chart(alt.layer(bars, rule, zero).properties(height=28 * len(loc) + 40), width="stretch")
        st.caption(
            "- Each bar is one region that **stopped being sampled for the last N years** while every other "
            "region kept its data.\n"
            "- **Longer bar = that region depends more on its own recent measurements.** These are the places "
            "where ships most need to keep going.\n"
            "- The thin line is the spread across 3 repeat runs. Grey bars are too small to be sure about.\n"
            "- Move the N slider to see how the damage grows with a longer gap.")
        if fA.exists():
            A = pd.read_csv(fA)
            a = A[A["eval_year"] == A["eval_year"].max()].copy()
            a["years_missing"] = a["eval_year"] - a["data_through"]
            a = a.sort_values("years_missing")
            st.subheader("If every region stopped at once")
            row = a[a["years_missing"] == N]
            if len(row):
                row = row.iloc[0]
                base = a.iloc[0]
                st.markdown(
                    f"**In short:** with the last **{N} year{'s' if N > 1 else ''}** missing everywhere, the "
                    f"whole-ocean error in {int(row['eval_year'])} rises from {base['rmse']:.1f} to "
                    f"**{row['rmse']:.1f} µatm**, and the estimate is too low by **{-row['bias']:.1f} µatm** on "
                    f"average (it never saw the recent, higher CO2 levels).")
            long = pd.concat([a.assign(measure="Typical error (RMSE)", v=a["rmse"]),
                              a.assign(measure="Too low by (bias)", v=-a["bias"])])
            line = alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("years_missing:Q", title="Years of recent data missing everywhere"),
                y=alt.Y("v:Q", title="µatm"),
                color=alt.Color("measure:N", scale=alt.Scale(range=[HELPS, HURTS]), legend=alt.Legend(title=None, orient="top")),
                tooltip=[alt.Tooltip("years_missing", title="Years missing"), alt.Tooltip("measure", title="Measure"),
                         alt.Tooltip("v", title="µatm", format=".1f")])
            mark = alt.Chart(pd.DataFrame({"x": [N]})).mark_rule(color=AXIS, strokeDash=[4, 4]).encode(x="x:Q")
            st.altair_chart(alt.layer(line, mark).properties(height=320), width="stretch")
            st.caption(
                "- Moving right = more years of recent data missing in **every** region at once.\n"
                "- **Blue:** the typical error. **Orange:** how far the estimate is too low on average. The "
                "orange line growing means the model increasingly underestimates ocean CO2.\n"
                "- The dashed line marks the N you chose above.")



args = cli_args()
st.title("Ocean data value explorer")
st.markdown("Which ocean measurements matter most for estimating ocean CO2, and what happens if we stop "
            "collecting them? Start with the **Start here** tab if this is your first visit.")

st.sidebar.header("Data")
results_dir = st.sidebar.text_input("Shapley results folder", args.results)
withholding_dir = st.sidebar.text_input("Missing-data results folder", args.withholding)
runs = discover_runs(results_dir)
if not runs.empty and not st.sidebar.checkbox("Show test runs", value=False,
                                              help="Short trial runs used to check the setup. Hidden by default "
                                                   "because they use too few combinations to trust."):
    runs = runs[~runs["name"].str.contains("smoke|test_", case=False, regex=True)]

WEIGHT_OPTIONS = ["Unweighted", "By ocean area"]
weighting = st.sidebar.radio(
    "Error weighting", WEIGHT_OPTIONS, index=1, key="weighting",
    help="How the error over the target region is scored. Unweighted: every 1x1 degree grid cell counts "
         "the same. By ocean area: each cell counts by the ocean area it covers (cos of latitude), so small "
         "high-latitude cells count less. Area-weighted results only exist for runs made with --area-weighted.")
want_weighted = weighting == "By ocean area"
if not runs.empty:
    runs = runs[runs["weighted"] == want_weighted]
    if runs.empty:
        st.sidebar.info(f"No {weighting.lower()} Shapley runs yet.")

# Starting set size (min coalition size). The Dec 2026 re-run (Results/testv3min0_*) uses 0; the original
# runs use 5. Both exist for the same model and target, so show one set at a time instead of mixing them.
START_SIZE_LABELS = {0: "0: every region gets credit (Dec 2026 re-run)",
                     5: "5: first 5 regions in each order get no credit (original runs)"}
if not runs.empty and runs["min_size"].nunique() > 1:
    start_size = st.sidebar.radio(
        "Starting set size", sorted(int(s) for s in runs["min_size"].unique()), index=0,
        format_func=lambda s: START_SIZE_LABELS.get(int(s), str(s)), key="start_size",
        help="Each of the 200 random orders starts from this many regions, which get no credit. "
             "0: every region is credited in every order, so the values add up to the error of guessing "
             "the average minus the final error. 5: the original runs, which skip the unstable models "
             "trained on only 1 to 4 regions. The missing-recent-data tabs are not affected: they always "
             "start from the older data.")
    runs = runs[runs["min_size"] == start_size]
if not runs.empty:  # tag labels only where two visible runs would otherwise look identical
    runs = runs.copy()
    dup = runs["label"].duplicated(keep=False)
    runs.loc[dup, "label"] = runs.loc[dup, "label"] + " [" + runs.loc[dup, "name"] + "]"

if not runs.empty:
    with st.sidebar.expander("Advanced: recalculate the values"):
        st.caption("Nothing is retrained. The values are recomputed from scores the runs already saved, "
                   "so changes are instant.")
        n_perm = st.slider("Combinations to average over", 1, int(runs["n_permutations"].max()),
                           int(runs["n_permutations"].max()),
                           help="Fewer combinations = quicker but noisier values. Try lowering it to see how "
                                "stable the ranking is.")
        min_size = st.slider("Minimum combination size", int(runs["min_size"].min()),
                             int(runs["n_sources"].min()) - 1, int(runs["min_size"].min()),
                             help="Only count a biome's contribution when it joins at least this many other "
                                  "biomes. Can be raised above what a run used, not lowered.")
else:
    n_perm, min_size = 200, 0


def settings_for(row) -> tuple[int, int]:
    return min(n_perm, int(row["n_permutations"])), max(min_size, int(row["min_size"]))


tabs = list(st.tabs(["Start here", "Which data matters?", "Compare climate models", "Every model and target",
                "Missing recent data", "Recent data: all models", "Season removal", "Year by year",
                "Details: combinations", "Biome maps"]))
year_tab = tabs.pop(7)  # taken out so the numbered tabs below keep their positions

# ---- Start here ----------------------------------------------------------
with tabs[0]:
    st.subheader("What this is")
    st.markdown(
        "We estimate surface ocean CO2 everywhere with a machine-learning model trained on ship "
        "measurements, which only cover a small part of the ocean. To test which measurements matter, we "
        "use **climate models as practice oceans**: the true CO2 is known everywhere, so we can measure "
        "exactly how much each block of data improves the estimate.")
    st.subheader("The tabs")
    st.markdown(
        "- **Which data matters?** For one climate model and one target region: which biomes' data "
        "help, which hurt, and how sure we are.\n"
        "- **Compare climate models:** the same question averaged over all climate models, so we can "
        "see which conclusions hold in every simulated ocean.\n"
        "- **Every model and target:** every biome's value in every climate model, side by side for each "
        "target region (biome 16, biome 11, whole ocean), with a CSV download.\n"
        "- **Missing recent data:** choose a number of years (N) and see how much worse the estimate "
        "gets if the last N years of measurements were never collected, in one region or everywhere.\n"
        "- **Recent data: all models:** the same question for every climate model at once, and how each "
        "biome's share changes as the window grows from 1 to 3 to 5 years.\n"
        "- **Season removal:** how much worse the estimate gets without one season's measurements in the "
        "south (e.g. winter, June to August, south of 30°S), compared with removing the same number of "
        "random measurements.\n"
        "- **Year by year:** the error of the estimate in each year from 2008 to 2023, and whether it is "
        "rising or falling.\n"
        "- **Biome maps** shows normalized source values for one model or their mean and spread across models, "
        "plus the pipeline's own charts for each run.\n"
        "- **Details: combinations** shows the sampled groups behind the estimates.")
    st.subheader("Definitions")
    for term, text in GLOSSARY.items():
        st.markdown(f"**{term}:** {text}")
    st.subheader("Data and years")
    st.markdown(f"Climate model inputs are monthly on a 1×1 degree grid, **{DATA_START} to {DATA_END}**. "
                "The model learns only from cells and months that real SOCAT ships visited, and the error (RMSE) "
                "is measured only on cells ships did **not** visit, so it is never graded on data it trained on. "
                "All months and cells of the test period are pooled into one RMSE.")
    st.markdown("**Which data matters? / Compare climate models** (Shapley value of each biome)")
    dates_panel([("Training", f"{DATA_START} to {DATA_END}", "SOCAT-sampled cells, all biomes"),
                 ("Error measured on", f"{TASK_START} to {DATA_END}", "Target region, cells ships did not visit")])
    st.markdown("**Missing recent data** (withholding the last N years; data ends in 2023)")
    st.markdown("| N | Always in training | Valued (one source per biome) | Error measured on |\n|---|---|---|---|\n"
                "| 1 | 1982 to 2022 | 2023 | 2023 |\n"
                "| 3 | 1982 to 2020 | 2021 to 2023 | 2021 to 2023 |\n"
                "| 3, every other year | 1982 to 2023 except 2019, 2021, 2023 | 2019, 2021, 2023 | 2019, 2021, 2023 |\n"
                "| 5 | 1982 to 2018 | 2019 to 2023 | 2019 to 2023 |")
    st.caption("Training rows are always SOCAT-sampled cells; the error is always on the target region's "
               "cells ships did not visit.")
    st.subheader("The 17 biomes")
    st.dataframe(pd.DataFrame([{"Number": k, "Code": c, "Name": n} for k, (c, n) in BIOMES.items()]),
                 hide_index=True, width="content")
    if not runs.empty:
        st.subheader("Runs available")
        st.dataframe(runs[["model", "member", "task_plain", "n_permutations", "min_size"]].rename(
            columns={"model": "Climate model", "member": "Member", "task_plain": "Target region",
                     "n_permutations": "Combinations", "min_size": "Min combination size"}),
            hide_index=True, width="stretch")
        column_guide([
            ("Climate model", "The simulated ocean used as the truth.", "Set when the run was started."),
            ("Member", "Which simulation of that climate model.", "The model's own label, for example r10i1p1f1."),
            ("Target region", "Where the error is measured.", "Set when the run was started."),
            ("Combinations", "How many random orders of adding biomes were averaged.", "Set when the run was started."),
            ("Min combination size", "How many biomes at the start of each order get no credit.",
             "Set when the run was started: 0 or 5."),
        ])

# ---- Which data matters? -------------------------------------------------
with tabs[1]:
    if runs.empty:
        st.info(f"No finished Shapley runs found in '{results_dir}' yet.")
    else:
        pick = st.selectbox("Climate model and target region", runs["label"], key="run_pick")
        r = runs.set_index("label").loc[pick]
        np_r, ms_r = settings_for(r)
        df = shapley(r["folder"], np_r, ms_r)
        top = df.iloc[0]
        helps = df[df["verdict"] == "Helps"]["biome"].tolist()
        hurts = df[df["verdict"] == "Hurts"]["biome"].tolist()
        st.markdown(
            f"**In short:** to estimate CO2 in the **{r['task_plain']}** (climate model {r['model']}), the most "
            f"valuable data comes from the **{top['biome']}**, which lowers the error by about "
            f"**{top['value']:.1f} µatm**. {len(helps)} biome(s) clearly help, {len(hurts)} clearly hurt, and "
            f"{len(df) - len(helps) - len(hurts)} could be worth nothing."
            + (f" Starting point: guessing the average everywhere gives an error of {r['baseline']:.1f} µatm."
               if np.isfinite(r["baseline"]) else ""))
        c1, c2, c3 = st.columns(3)
        c1.metric("Climate model", f"{r['model']} {r['member']}")
        c2.metric("Combinations averaged", f"{np_r} of {r['n_permutations']}")
        c3.metric("Minimum combination size", ms_r)
        dates_panel([("Training", f"{DATA_START} to {DATA_END}", "SOCAT-sampled cells, all biomes"),
                     ("Error measured on", f"{TASK_START} to {DATA_END}",
                      f"{r['task_plain']}, cells ships did not visit")])
        st.altair_chart(value_chart(df, "value", "low", "high", "Error removed by adding this biome's data (µatm)",
                                    [("biome", "Biome"), ("value", "Value (µatm)"), ("low", "Low"),
                                     ("high", "High"), ("verdict", "Verdict")]), width="stretch")
        how_to_read(
            "- Each bar is one biome's data. **Longer bar to the right = more useful** for estimating CO2 in the "
            "target region. A bar to the left of zero means adding that data made the estimate slightly worse.\n"
            "- The thin dark line on each bar is the **uncertainty range**. If it crosses zero, the data might "
            "be worth nothing; those bars are grey.\n"
            "- Values are in **µatm of error removed**. For scale, ocean CO2 is around 370 µatm.\n"
            "- Hover over a bar for exact numbers.")
        glossary("Value (Shapley value)", "Error (RMSE, µatm)", "Uncertainty bar", "Minimum combination size")
        st.subheader("Ranking")
        df = df.assign(rank=np.arange(1, len(df) + 1))
        st.dataframe(df[["rank", "biome", "value", "low", "high", "verdict", "times"]].rename(columns={
            "rank": "Rank", "biome": "Biome", "value": "Value (µatm)", "low": "Range low", "high": "Range high",
            "verdict": "Verdict", "times": "Times measured"}).round(2), width="stretch", hide_index=True)
        column_guide([
            ("Rank", "1 = the most useful data in this climate model.", "Biomes sorted by Value, highest first."),
            ("Value (µatm)", "How much this biome's data lowers the error. Negative = it raises the error.",
             "In each random order: error before adding the biome minus error after. Then the average over the orders."),
            ("Range low, Range high", "Where the value would likely fall (95%) with different random orders.",
             "Value minus or plus 1.96 times the standard error (standard deviation over orders, divided by the square "
             "root of Times measured)."),
            ("Verdict", "Whether we can trust the sign of the value.",
             "Helps if the whole range is above 0, Hurts if it is all below 0, otherwise Unclear."),
            ("Times measured", "How many orders gave this biome credit.",
             f"Orders where it was added after the first {ms_r} biomes, out of {np_r}."),
        ], f"{top['biome']} is rank 1. Over {int(top['times'])} orders, adding its data lowered the error by "
           f"{top['value']:.2f} µatm on average, with a likely range of {top['low']:.2f} to {top['high']:.2f}.")

# ---- Compare climate models ----------------------------------------------
with tabs[2]:
    if runs.empty:
        st.info("No finished Shapley runs yet.")
    else:
        task = st.selectbox("Target region", sorted(runs["task_plain"].unique()), key="task_pick")
        norm = st.radio("Show values as", ["Share of total (recommended)", "Share of net total", "Raw µatm"],
                        horizontal=True, help="Share of total: each model's values divided by the sum of their "
                                              "absolute values, so every model counts equally.")
        sub = runs[runs["task_plain"] == task]
        cols = {}
        for _, row in sub.iterrows():
            v = shapley(row["folder"], *settings_for(row)).set_index("code")["value"]
            if norm.startswith("Share of total"):
                v = v / v.abs().sum()
            elif norm.startswith("Share of net"):
                v = v / v.sum()
            cols[row["model"]] = v
        wide = pd.DataFrame(cols)
        summ = pd.DataFrame({"mean": wide.mean(axis=1), "spread": wide.std(axis=1, ddof=1)})
        summ = summ.sort_values("mean", ascending=False).reset_index().rename(columns={"index": "code"})
        summ["biome"] = summ["code"].map(plain)
        summ["low"], summ["high"] = summ["mean"] - summ["spread"], summ["mean"] + summ["spread"]
        n_models = len(wide.columns)
        unit = {"Raw µatm": "µatm"}.get(norm, "share of total")
        st.markdown(f"**{n_models} climate model(s)** finished for this region: {', '.join(wide.columns)}.")
        dates_panel([("Training", f"{DATA_START} to {DATA_END}", "SOCAT-sampled cells, all biomes"),
                     ("Error measured on", f"{TASK_START} to {DATA_END}", f"{task}, cells ships did not visit")])
        if n_models == 1:
            st.info("Only one climate model has finished for this region so far, so there is no average or "
                    "spread yet. More appear here automatically as runs finish (refresh the page).")
        top = summ.iloc[0]
        st.markdown(f"**In short:** averaged over the climate models, the most valuable data for the "
                    f"**{task}** comes from the **{top['biome']}**.")
        st.altair_chart(value_chart(summ, "mean", "low" if n_models > 1 else None, "high" if n_models > 1 else None,
                                    f"Average value across climate models ({unit})",
                                    [("biome", "Biome"), ("mean", "Average"), ("spread", "Spread")],
                                    color_by_verdict=False), width="stretch")
        how_to_read(
            "- Each bar is the **average value of one biome's data across all climate models**.\n"
            "- The thin dark line shows the **spread between models** (plus or minus one standard deviation). "
            "A short line means every simulated ocean agrees; a long one means the result depends on the model.\n"
            "- 'Share of total' rescales each model so they count equally: a value of 0.3 means that biome "
            "accounts for 30% of that model's total.")
        glossary("Normalizing", "Spread across models", "Climate model (testbed)")
        table = wide.loc[summ["code"]].copy()
        table.index = summ["biome"]
        table["Average"], table["Spread"] = summ["mean"].values, summ["spread"].values
        table.insert(0, "Rank", np.arange(1, len(table) + 1))
        st.subheader("Ranking by average value")
        st.dataframe(table.round(3), width="stretch")
        how_c = ("The biome's raw value in that model (µatm)." if norm == "Raw µatm" else
                 "The biome's raw value divided by the sum of all values in that model, "
                 + ("ignoring minus signs." if norm.startswith("Share of total") else "keeping minus signs.")
                 + " 0.12 means 12%.")
        first_c = wide.loc[summ["code"].iloc[0]]
        column_guide([
            ("Rank", "1 = the most valuable data on average. It may not be first in every model.",
             "Biomes sorted by Average, highest first. It can change with 'Show values as'."),
            ("Each climate model", "The biome's value in that simulated ocean.", how_c),
            ("Average", "The biome's typical value.", "Sum of the climate model columns divided by the number of models."),
            ("Spread", "How much the models disagree. Small = they agree.",
             "Standard deviation of the climate model columns."),
        ], f"{top['biome']}: ({' + '.join(f'{x:.3f}' for x in first_c)}) / {n_models} = {top['mean']:.3f}"
           + (f", with a spread of {top['spread']:.3f}." if n_models > 1 else ".")
           + " If the gap between two ranks is smaller than their spread, treat them as a near tie.")
        if n_models > 1:
            st.subheader("Rank in each climate model")
            ranks = wide.loc[summ["code"]].rank(ascending=False, method="min").astype(int)
            ranks.index = summ["biome"]
            ranks["Best rank"], ranks["Worst rank"] = ranks.min(axis=1), ranks.max(axis=1)
            ranks.insert(0, "Overall rank", np.arange(1, len(ranks) + 1))
            st.dataframe(ranks, width="stretch")
            st.caption("1 = most valuable biome in that climate model. If a biome's best and worst ranks are close, "
                       "all models agree on how important it is.")
            column_guide([
                ("Overall rank", "The rank from the table above.", "Biomes sorted by their average across models."),
                ("Each climate model", "The biome's place in that model alone.",
                 "Biomes sorted by value within that model, highest first."),
                ("Best rank, Worst rank", "How far the biome moves between models.",
                 "The smallest and largest number across the climate model columns."),
            ], f"{ranks.index[0]} is rank 1 overall. Across the models its place ranges from "
               f"{ranks['Best rank'].iloc[0]} to {ranks['Worst rank'].iloc[0]}.")
        st.download_button("Download this table (CSV)", table.to_csv(), file_name=f"values_across_models.csv")

# ---- Every model and target ------------------------------------------------
with tabs[3]:
    if runs.empty:
        st.info("No finished Shapley runs yet.")
    else:
        st.markdown("Every biome's Shapley value in **every climate model**, shown separately for each target "
                    "region. Use this to check whether a result holds in each model, not just on average.")
        show = st.radio("Show values as", ["Raw µatm", "Share of total"], horizontal=True, key="all_norm",
                        help="Raw µatm: error removed by that biome's data. Share of total: that value divided by "
                             "the sum of the absolute values for the same model and target.")
        col = "value" if show == "Raw µatm" else "share"
        rows = []
        for _, row in runs.iterrows():
            v = shapley(row["folder"], *settings_for(row))
            tot = v["value"].abs().sum()
            for r in v.itertuples():
                rows.append(dict(target=row["task_plain"], model=row["model"], member=row["member"],
                                 code=r.code, biome=r.biome, value=r.value, share=r.value / tot if tot else np.nan,
                                 low=r.low, high=r.high, verdict=r.verdict))
        L = pd.DataFrame(rows)
        targets = sorted(L["target"].unique())
        pick_t = st.multiselect("Target regions", targets, default=targets, key=f"all_targets_{want_weighted}")  # one key per weighting: the targets differ
        all_models = sorted(L["model"].unique())
        pick_m = st.multiselect("Climate models", all_models, default=all_models, key="all_models",
                                help="Show one, some or all of the climate models. Rank, Average and Spread use only "
                                     "the models chosen here.")
        if not pick_m:
            st.info("Choose at least one climate model.")
        fmt = ".2f" if col == "value" else ".1%"
        for target in pick_t if pick_m else []:
            sub = L[(L["target"] == target) & L["model"].isin(pick_m)]
            if sub.empty:
                continue
            models = sorted(sub["model"].unique())
            st.subheader(target)
            st.caption(f"{len(models)} climate model(s): {', '.join(models)}. Error measured on {TASK_START} to "
                       f"{DATA_END}, cells ships did not visit.")
            order = sub.groupby("biome")[col].mean().sort_values(ascending=False).index.tolist()
            chart = alt.Chart(sub).mark_bar(height=max(3, 16 // len(models))).encode(
                y=alt.Y("biome:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
                yOffset=alt.YOffset("model:N", sort=models),
                x=alt.X(f"{col}:Q", title="Error removed (µatm)" if col == "value" else "Share of that model's total",
                        axis=alt.Axis(format=fmt)),
                color=alt.Color("model:N", sort=models, legend=alt.Legend(title="Climate model", orient="top")),
                tooltip=[alt.Tooltip("biome", title="Biome"), alt.Tooltip("model", title="Climate model"),
                         alt.Tooltip("value", title="Value (µatm)", format=".2f"),
                         alt.Tooltip("share", title="Share of total", format=".1%"),
                         alt.Tooltip("low", title="Range low", format=".2f"),
                         alt.Tooltip("high", title="Range high", format=".2f"),
                         alt.Tooltip("verdict", title="Verdict")])
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS).encode(x="x:Q")
            st.altair_chart(alt.layer(chart, zero).properties(height=26 * len(order) + 40), width="stretch")
            wide = sub.pivot_table(index="biome", columns="model", values=col, aggfunc="first").loc[order, models]
            wide["Average"] = wide[models].mean(axis=1)
            if len(models) > 1:
                wide["Spread"] = wide[models].std(axis=1, ddof=1)
            wide.insert(0, "Rank", np.arange(1, len(wide) + 1))
            totals = sub.groupby("model")["value"].sum().reindex(models)
            st.dataframe(wide.round(3 if col == "value" else 4), width="stretch")
            st.caption("Values add up to (µatm): " + ", ".join(f"{m} {t:.2f}" for m, t in totals.items())
                       + (". Ranked by the average across the models shown." if len(models) > 1 else "."))
            first_e = wide.iloc[0]
            f_e = (lambda x: f"{x:.3f}") if col == "value" else (lambda x: f"{x:.1%}")
            column_guide([
                ("Rank", "1 = the most valuable data for this target on average.", "Biomes sorted by Average, highest first."),
                ("Each climate model", "The biome's value in that model.",
                 "The raw value: error removed (µatm), averaged over the random orders." if col == "value" else
                 "The raw value divided by the sum of all values in that model, ignoring minus signs. 0.12 means 12%."),
                ("Average", "The biome's typical value.", "Mean of the climate model columns."),
                ("Spread", "How much the models disagree. Small = they agree. Not shown for a single model.",
                 "Standard deviation of the climate model columns."),
                ("Values add up to", "Total error removed by all biomes in each model.",
                 "Sum of the raw values. With starting set size 0 this equals the error of guessing the average minus "
                 "the error with all data."),
            ], f"{wide.index[0]}: ({' + '.join(f_e(first_e[m]) for m in models)}) / {len(models)} = {f_e(first_e['Average'])}.")
        how_to_read(
            "- Each group of bars is one biome; each colored bar is one climate model.\n"
            "- **Bars to the right = that biome's data lowers the error** in that model. Bars to the left make "
            "it slightly worse.\n"
            "- If the colored bars in a group are about the same length, every climate model agrees.\n"
            "- Hover over a bar for the exact value, its uncertainty range and the share of total.")
        glossary("Value (Shapley value)", "Normalizing", "Climate model (testbed)")
        out = L.rename(columns={"target": "Target region", "model": "Climate model", "member": "Member",
                                "code": "Biome code", "biome": "Biome", "value": "Value (µatm)",
                                "share": "Share of total", "low": "Range low", "high": "Range high",
                                "verdict": "Verdict"})
        st.download_button("Download every value (CSV)", out.to_csv(index=False),
                           file_name=f"shapley_values_every_model_{'area_weighted' if want_weighted else 'unweighted'}.csv")

# ---- Missing recent data ---------------------------------------------------
with tabs[4]:
    W = discover_withhold(results_dir)
    if not W.empty:
        W = W[W["weighted"] == want_weighted]
    if W.empty:
        st.info(f"No {weighting.lower()} withholding runs found in '{results_dir}' yet. They come from "
                "data_valuation_v3_XGB_withhold.py --withhold-years N"
                + (" --area-weighted" if want_weighted else "") + ". Switch 'Error weighting' in the sidebar "
                "to see the other kind.")
    else:
        AVG = "All models (average)"
        models_w = sorted(W["model"].unique())
        opts_w = ([AVG] if len(models_w) > 1 else []) + models_w
        model_w = st.selectbox("Climate model", opts_w, key="w_model",
                               help="'All models (average)' averages each biome's value over every climate model "
                                    "that has finished this run.") if len(opts_w) > 1 else opts_w[0]
        is_avg = model_w == AVG
        Wm = W if is_avg else W[W["model"] == model_w]
        task_w = st.selectbox("Target region", sorted(Wm["task_plain"].unique()), key="w_task")
        Wt = Wm[Wm["task_plain"] == task_w].sort_values("wkey")
        keys_w = sorted(Wt["wkey"].unique())
        lab_w = dict(zip(Wt["wkey"], Wt["wlabel"]))
        cons_keys = [k for k in keys_w if float(k).is_integer()]
        wk = st.radio("Years of recent data missing", options=keys_w,
                      index=keys_w.index(max(cons_keys)) if cons_keys else 0, horizontal=True, key="w_n",
                      format_func=lambda k: lab_w[k],
                      help="Pretend these years of measurements were never collected. 'Every other year' = "
                           "2019, 2021 and 2023 are valued while 2020 and 2022 stay in training.")
        sel = Wt[Wt["wkey"] == wk]
        if is_avg:
            df = average_over_models(sel)
            row = dict(period=sel["period"].iloc[0], is_alt=bool(sel["is_alt"].iloc[0]), N=int(sel["N"].iloc[0]),
                       base_rmse=sel["base_rmse"].mean(), all_rmse=sel["all_rmse"].mean(), gain=sel["gain"].mean(),
                       weighted=bool(sel["weighted"].iloc[0]))
            who = f"the average of **{sel['model'].nunique()} climate models** ({', '.join(sorted(sel['model']))})"
        else:
            row = sel.iloc[0]
            df = withhold_values(row["folder"])
            who = f"climate model **{model_w}**"
        N = int(row["N"])
        base_txt, valued_txt = window_text(row)
        top = df.head(3)
        st.markdown(
            f"**In short:** {who}, target **{task_w}**, years **{valued_txt}**. "
            f"Without any measurements from those years, the error would be "
            f"**{row['base_rmse']:.2f} µatm**; with them it is **{row['all_rmse']:.2f} µatm**, so that data "
            f"is worth **{row['gain']:.2f} µatm**. The most valuable data comes from "
            + ", then ".join(f"**{r.biome}** ({r.value:.2f})" for r in top.itertuples()) + ".")
        c1, c2, c3 = st.columns(3)
        c1.metric("Error without that data" + (" (average)" if is_avg else ""), f"{row['base_rmse']:.2f} µatm")
        c2.metric("Error with that data" + (" (average)" if is_avg else ""), f"{row['all_rmse']:.2f} µatm",
                  delta=f"{-row['gain']:.2f} µatm", delta_color="inverse")
        c3.metric("Error weighting", "By ocean area" if row["weighted"] else "Unweighted",
                  help="Unweighted: every 1x1 degree grid cell counts equally. By ocean area: cells are weighted by cos(latitude).")
        dates_panel([("Always in training (no credit)", base_txt, "SOCAT-sampled cells, all biomes"),
                     ("Valued (one source per biome)", valued_txt, "SOCAT-sampled cells, each biome separately"),
                     ("Error measured on", valued_txt, f"{task_w}, cells ships did not visit")])
        st.altair_chart(value_chart(df, "value", "low", "high",
                                    f"Error removed by this biome's data from {valued_txt} (µatm)"
                                    + (", average over models" if is_avg else ""),
                                    [("biome", "Biome"), ("value", "Value (µatm)"),
                                     ("low", "Lowest model" if is_avg else "Low"),
                                     ("high", "Highest model" if is_avg else "High"), ("verdict", "Verdict")]),
                        width="stretch")
        how_to_read(
            f"- The model always has **{base_txt}** from every biome. "
            f"Each bar is one biome's measurements from **{valued_txt}**.\n"
            "- **Longer bar = that biome's measurements from those years matter more** for the target region.\n"
            + ("- **Average view:** the bar is the average over climate models and the thin dark line runs from "
               "the lowest to the highest model. Blue = it helps in every model, orange = it hurts in every "
               "model, grey = the models disagree.\n" if is_avg else
               "- The values add up to the total worth of that data (shown above).\n"
               "- The thin dark line is the uncertainty range; grey bars could be worth nothing.\n")
            + ("- **Every other year:** 2020 and 2022 stay in training, so the model already knows the recent "
               "trend and the valued years are worth less than 3 years in a row.\n" if row["is_alt"] else ""))
        st.subheader("Ranking")
        abs_tot = df["value"].abs().sum()
        rank_df = df.assign(rank=np.arange(1, len(df) + 1))
        if not is_avg:
            rank_df["share"] = df["value"] / abs_tot if abs_tot else np.nan
        st.dataframe(rank_df[["rank", "biome", "value", "share", "low", "high", "verdict"]].rename(columns={
            "rank": "Rank", "biome": "Biome", "value": "Value (µatm)" + (", average" if is_avg else ""),
            "share": "Share of total" + (", average" if is_avg else ""),
            "low": "Lowest model" if is_avg else "Range low", "high": "Highest model" if is_avg else "Range high",
            "verdict": "Verdict"}).round(3), width="stretch", hide_index=True)
        if is_avg:
            st.caption("Value = average over the climate models of each biome's raw value (µatm). Share = average of "
                       "each model's share (value divided by the sum of that model's value sizes), so every model "
                       "counts equally.")
        else:
            st.caption(f"The values add up to {row['gain']:.2f} µatm, the total worth of that data. "
                       f"Share = value divided by the sum of the values' sizes ({abs_tot:.2f} µatm), so "
                       "the shares' sizes add up to 100% and a negative share means that data made the estimate worse.")

        t5 = rank_df.iloc[0]
        column_guide([
            ("Rank", "1 = the most useful recent data for this target.", "Biomes sorted by Value, highest first."),
            ("Value (µatm)", f"How much this biome's data from {valued_txt} lowers the error.",
             "Older data is always in training. The recent data is added one biome at a time in random orders, and the "
             "drops in error are averaged." + (" Then averaged over the climate models." if is_avg else "")),
            ("Share of total", "The biome's part of all effects. 0.4 means 40%.",
             "Value divided by the sum of all values, ignoring minus signs."
             + (" Done in each model first, then averaged." if is_avg else "")),
            (("Lowest model, Highest model", "How much the climate models disagree.",
              "The smallest and largest value across the models.") if is_avg else
             ("Range low, Range high", "Where the value would likely fall (95%) with different random orders.",
              "Value minus or plus 1.96 times the standard error.")),
            ("Verdict", "Whether we can trust the sign of the value.",
             ("Helps if it is above 0 in every model, Hurts if below 0 in every model, otherwise Unclear." if is_avg else
              "Helps if the whole range is above 0, Hurts if it is all below 0, otherwise Unclear.")),
        ], f"{t5['biome']} is worth {t5['value']:.2f} µatm, which is {t5['share']:.0%} of the total.")

        st.subheader("How the cost of a gap grows")
        cols_t = ["gain", "base_rmse", "all_rmse"]
        trend = Wt[~Wt["is_alt"]].groupby("N")[cols_t].mean().reset_index()
        trend_alt = Wt[Wt["is_alt"]].groupby("N")[cols_t].mean().reset_index()
        tips_t = [alt.Tooltip("N", title="Years missing"), alt.Tooltip("gain", title="Worth (µatm)", format=".2f"),
                  alt.Tooltip("base_rmse", title="Error without", format=".2f"),
                  alt.Tooltip("all_rmse", title="Error with", format=".2f")]
        layers_t = [alt.Chart(trend).mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=2, color=HELPS).encode(
            x=alt.X("N:Q", title="Years of recent data missing (N)", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("gain:Q", title="Worth of that data (µatm of error)"), tooltip=tips_t),
            alt.Chart(pd.DataFrame({"x": [N]})).mark_rule(color=AXIS, strokeDash=[4, 4]).encode(x="x:Q")]
        if not trend_alt.empty:
            layers_t.append(alt.Chart(trend_alt).mark_point(shape="diamond", size=160, filled=True, color=HURTS)
                            .encode(x="N:Q", y="gain:Q", tooltip=tips_t))
        st.altair_chart(alt.layer(*layers_t).properties(height=280), width="stretch")
        how_to_read("- Each blue point: how much worse the estimate of the target region gets when the last N "
                    "years in a row are missing everywhere" + (" (average over models)" if is_avg else "") + ".\n"
                    "- The orange diamond at 3 is the every-other-year run (2019, 2021, 2023). It sits lower because "
                    "2020 and 2022 stay in training.\n- The dashed line marks the window you chose.")
        glossary("Years withheld (N)", "Value (Shapley value)", "Error (RMSE, µatm)", "Uncertainty bar")

    wdir = Path(withholding_dir)
    if (wdir / "partB_withholding_deltas.csv").exists():
        with st.expander("Earlier test on the older testbed files (13 biomes, before the v3 pipeline)"):
            older_testbed_section()

# ---- Recent data: all models -------------------------------------------------
with tabs[5]:
    W = discover_withhold(results_dir)
    if not W.empty:
        W = W[W["weighted"] == want_weighted]
    if W.empty:
        st.info(f"No {weighting.lower()} withholding runs found in '{results_dir}' yet.")
    else:
        st.markdown("Every climate model at once. The model always keeps all older data; each biome's data from "
                    "the last N years is valued separately. Runs appear here automatically as they finish "
                    "(refresh the page).")
        task_a = st.selectbox("Target region", sorted(W["task_plain"].unique()), key="a_task")
        Wa_all = W[W["task_plain"] == task_a].sort_values(["model", "wkey"])
        Wa = Wa_all[~Wa_all["is_alt"]]  # consecutive windows: the lines over N
        Wa_alt = Wa_all[Wa_all["is_alt"]]  # every-other-year windows: shown as their own column / diamonds
        Ns = sorted(Wa["N"].unique())
        wcols = Wa_all.drop_duplicates("wkey").sort_values("wkey")["wshort"].tolist()
        if not Wa_alt.empty:
            st.caption("**3y alt** = every other year: each biome's 2019, 2021 and 2023 data is valued while 2020 "
                       "and 2022 stay in training. It is a different design from **3y** (2021 to 2023 in a row), "
                       "so it is shown as its own column and as diamonds, not on the lines.")

        st.subheader("1. How much the recent data is worth in each model")
        tot = Wa_all.pivot_table(index="model", columns="wshort", values="gain", aggfunc="first")
        tot = tot[[c for c in wcols if c in tot.columns]]
        tot.loc["Average"] = tot.mean()
        st.dataframe(tot.round(2), width="stretch")
        st.caption(f"Error removed by adding the recent data, in µatm of {'area-weighted' if want_weighted else 'unweighted'} RMSE (error with older "
                   "data only minus error with the recent data too). Negative = the recent data made the "
                   "estimate worse. None = not finished yet.")
        best_w = max(Ns)
        ex_w = Wa[Wa["N"] == best_w].iloc[0]
        column_guide([
            ("Each row", "One climate model. The last row is their average.", "Average = mean of the rows above."),
            ("1y, 3y, 5y", "What the last 1, 3 or 5 years of data are worth.",
             "Error with older data only minus error with the recent data added, measured on those same years."),
            ("3y alt", "What 2019, 2021 and 2023 are worth when 2020 and 2022 stay in training.", "Same subtraction."),
        ], f"{ex_w['model']}, {best_w}y: {ex_w['base_rmse']:.2f} - {ex_w['all_rmse']:.2f} = {ex_w['gain']:.2f} µatm.")
        gl = alt.Chart(Wa).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
            x=alt.X("N:Q", title="Years of recent data (N)", scale=alt.Scale(domain=[min(Ns), max(Ns)]),
                    axis=alt.Axis(values=Ns, format="d")),
            y=alt.Y("gain:Q", title="Error removed (µatm)"),
            color=alt.Color("model:N", legend=alt.Legend(title="Climate model", orient="top")),
            tooltip=[alt.Tooltip("model", title="Climate model"), alt.Tooltip("N", title="Years"),
                     alt.Tooltip("gain", title="Error removed (µatm)", format=".2f"),
                     alt.Tooltip("base_rmse", title="Error, older data only", format=".2f"),
                     alt.Tooltip("all_rmse", title="Error, with recent data", format=".2f")])
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=AXIS).encode(y="y:Q")
        layers_g = [gl, zero]
        if not Wa_alt.empty:
            layers_g.append(alt.Chart(Wa_alt).mark_point(shape="diamond", size=130, filled=True).encode(
                x="N:Q", y="gain:Q", color=alt.Color("model:N"),
                tooltip=[alt.Tooltip("model", title="Climate model"), alt.Tooltip("wlabel", title="Window"),
                         alt.Tooltip("gain", title="Error removed (µatm)", format=".2f")]))
        st.altair_chart(alt.layer(*layers_g).properties(height=280), width="stretch")
        if not Wa_alt.empty:
            st.caption("Diamonds at 3 = every other year (2019, 2021, 2023).")

        rows = []
        for r in Wa_all.itertuples():
            v = withhold_values(r.folder)
            s_abs = v["value"].abs().sum()
            for b in v.itertuples():
                rows.append(dict(model=r.model, N=r.N, wkey=r.wkey, wshort=r.wshort, is_alt=r.is_alt,
                                 code=b.code, biome=b.biome, value=b.value,
                                 share=b.value / s_abs if s_abs else np.nan, low=b.low, high=b.high,
                                 verdict=b.verdict))
        A_all = pd.DataFrame(rows)
        A = A_all[~A_all["is_alt"]]
        show_a = st.radio("Show values as", ["Share of total (recommended)", "Raw µatm"], horizontal=True,
                          key="a_norm", help="Share of total: a biome's value divided by the sum of the sizes "
                                             "of all values for that model, target and N, so every model "
                                             "counts equally. Raw µatm: error removed by that biome's data.")
        col = "share" if show_a.startswith("Share") else "value"
        fmt = ".0%" if col == "share" else ".2f"
        unit = "share of total" if col == "share" else "µatm"

        st.subheader("2. Each biome's value, by window length")
        AVG_H = "All models (average)"
        pick_h = st.selectbox("Climate model for this heatmap", [AVG_H] + sorted(A_all["model"].unique()), key="a_heat",
                              help="Show the average over the climate models, or one climate model on its own.")
        is_avg_h = pick_h == AVG_H
        M_all = A_all.groupby(["biome", "wshort"])[col].agg(["mean", "min", "max", "count"]).reset_index()
        M = A.groupby(["biome", "N"])[col].agg(["mean", "min", "max", "count"]).reset_index()
        order = (M[M["N"] == max(Ns)] if (M["N"] == max(Ns)).any() else M).groupby("biome")["mean"].mean() \
            .sort_values(ascending=False).index.tolist()
        if is_avg_h:
            H = M_all.rename(columns={"mean": "cell"})
            tips_h = [alt.Tooltip("cell", title="Average", format=fmt), alt.Tooltip("min", title="Lowest model", format=fmt),
                      alt.Tooltip("max", title="Highest model", format=fmt), alt.Tooltip("count", title="Models")]
        else:
            H = A_all[A_all["model"] == pick_h].assign(cell=lambda d: d[col])
            tips_h = [alt.Tooltip("value", title="Value (µatm)", format=".2f"),
                      alt.Tooltip("share", title="Share of total", format=".1%"),
                      alt.Tooltip("low", title="Range low (µatm)", format=".2f"),
                      alt.Tooltip("high", title="Range high (µatm)", format=".2f"), alt.Tooltip("verdict", title="Verdict")]
        # One color scale for every choice, so a shade means the same thing in each model and in the average.
        top_h = float(max(A_all[col].abs().max(), M_all["mean"].abs().max()))
        x_h = alt.X("wshort:O", title="Window (y = years; alt = every other year)", sort=wcols, axis=alt.Axis(labelAngle=0))
        y_h = alt.Y("biome:N", sort=order, title=None, axis=alt.Axis(labelLimit=320))
        heat = alt.Chart(H).mark_rect().encode(
            x=x_h, y=y_h,
            color=alt.Color("cell:Q", title=f"{'Average' if is_avg_h else 'Value'} ({unit})",
                            scale=alt.Scale(scheme="blueorange", domain=[-top_h, top_h], reverse=True),
                            legend=alt.Legend(format=fmt)),
            tooltip=[alt.Tooltip("biome", title="Biome"), alt.Tooltip("wshort", title="Window")] + tips_h)
        txt = alt.Chart(H).mark_text(fontSize=11).encode(
            x=x_h, y=y_h, text=alt.Text("cell:Q", format=fmt),
            color=alt.condition(f"abs(datum.cell) > {0.55 * top_h}", alt.value("white"), alt.value("black")))
        st.altair_chart(alt.layer(heat, txt).properties(height=24 * len(order) + 30), width="stretch")
        st.caption((f"Average of {A_all['model'].nunique()} climate models." if is_avg_h else f"{pick_h} only.")
                   + " Biomes stay in the same order (by the average for the longest window) and colors keep the same "
                     "scale, so you can switch models and compare.")
        how_to_read(("- Each cell is one biome's value averaged over the climate models.\n" if is_avg_h else
                     f"- Each cell is one biome's value in {pick_h}.\n")
                    + "- Blue = its recent data lowers the error; orange = it makes the estimate worse.\n"
                    "- Read across a row to see whether a biome matters more or less as the window grows.\n"
                    "- An empty cell means there was no ship data from that biome in those years.\n"
                    + ("- Hover for the lowest and highest model, which shows how much the models agree."
                       if is_avg_h else "- Hover for the raw value, its uncertainty range and the verdict."))

        st.subheader("3. One biome's value over window length")
        pick_b = st.multiselect("Biomes", order, default=order[:3], key="a_biomes")
        pick_l = st.selectbox("Climate model for this chart", [AVG_H] + sorted(A_all["model"].unique()), key="a_line",
                              help="Show the average over the climate models, or one climate model on its own.")
        if pick_b and pick_l != AVG_H:
            S1 = A[A["biome"].isin(pick_b) & (A["model"] == pick_l)].copy()
            scale1 = (S1["share"] / S1["value"]).where(S1["value"] != 0) if col == "share" else pd.Series(1.0, S1.index)
            S1["lo"], S1["hi"] = S1["low"] * scale1, S1["high"] * scale1
            x1 = alt.X("N:Q", title="Years of recent data (N)", axis=alt.Axis(values=Ns, format="d"))
            c1l = alt.Color("biome:N", legend=alt.Legend(title="Biome", orient="top", labelLimit=300))
            band1 = alt.Chart(S1).mark_area(opacity=0.15).encode(
                x=x1, y=alt.Y("lo:Q", title=f"Value ({unit})", axis=alt.Axis(format=fmt)), y2="hi:Q", color=c1l)
            line1 = alt.Chart(S1).mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=3).encode(
                x=x1, y=f"{col}:Q", color=c1l,
                tooltip=[alt.Tooltip("biome", title="Biome"), alt.Tooltip("N", title="Years"),
                         alt.Tooltip("value", title="Value (µatm)", format=".2f"),
                         alt.Tooltip("share", title="Share of total", format=".1%"),
                         alt.Tooltip("verdict", title="Verdict")])
            st.altair_chart(alt.layer(band1, line1, zero).properties(height=320), width="stretch")
            how_to_read(f"- Each line is one biome's value in {pick_l}. The shaded band is its uncertainty range (95%).\n"
                        "- A rising line means that biome's recent data matters more when more years are missing.")
        elif pick_b:
            S = A[A["biome"].isin(pick_b)]
            Mb = M[M["biome"].isin(pick_b)]
            band = alt.Chart(Mb).mark_area(opacity=0.15).encode(
                x=alt.X("N:Q", title="Years of recent data (N)", axis=alt.Axis(values=Ns, format="d")),
                y=alt.Y("min:Q", title=f"Value ({unit})", axis=alt.Axis(format=fmt)), y2="max:Q",
                color=alt.Color("biome:N", legend=alt.Legend(title="Biome", orient="top", labelLimit=300)))
            mean_l = alt.Chart(Mb).mark_line(point=alt.OverlayMarkDef(size=80), strokeWidth=3).encode(
                x="N:Q", y="mean:Q", color="biome:N",
                tooltip=[alt.Tooltip("biome", title="Biome"), alt.Tooltip("N", title="Years"),
                         alt.Tooltip("mean", title="Average", format=fmt), alt.Tooltip("count", title="Models")])
            dots = alt.Chart(S).mark_point(size=40, filled=True, opacity=0.6).encode(
                x="N:Q", y=f"{col}:Q", color="biome:N", shape=alt.Shape("model:N", legend=alt.Legend(title="Climate model")),
                tooltip=[alt.Tooltip("biome", title="Biome"), alt.Tooltip("model", title="Climate model"),
                         alt.Tooltip("N", title="Years"), alt.Tooltip("value", title="Value (µatm)", format=".2f"),
                         alt.Tooltip("share", title="Share of total", format=".1%"),
                         alt.Tooltip("verdict", title="Verdict")])
            st.altair_chart(alt.layer(band, mean_l, dots, zero).properties(height=320), width="stretch")
            how_to_read("- Thick line = average across climate models. Shaded band = lowest to highest model. "
                        "Small markers = each climate model.\n- A rising line means that biome's recent data "
                        "matters more when more years are missing.")

        st.subheader("4. Every value")
        wide = A_all.pivot_table(index="biome", columns=["wkey", "wshort", "model"], values=col,
                                 aggfunc="first").reindex(order)
        wide.columns = [f"{w} {m}" for _, w, m in wide.columns]
        st.dataframe(wide.round(3), width="stretch")
        w6 = A_all[A_all["biome"] == order[0]].sort_values(["N", "model"]).iloc[-1]
        column_guide([
            ("biome", "Whose recent data is being valued.", "Sorted by the average value for the longest window."),
            ("Each other column", "Window, then climate model. '5y CESM2' = the last 5 years in CESM2.",
             "The raw value (µatm)." if col == "value" else
             "The raw value divided by the sum of all values for that model and window, ignoring minus signs. 0.4 means 40%."),
        ], f"{order[0]}, {w6['wshort']} {w6['model']}: {w6['value']:.2f} µatm, a share of {w6['share']:.0%}.")
        out = A_all.drop(columns=["wkey", "is_alt"]).assign(target=task_a).rename(columns={
            "target": "Target region", "model": "Climate model", "N": "Years of recent data", "wshort": "Window",
            "code": "Biome code",
            "biome": "Biome", "value": "Value (µatm)", "share": "Share of total", "low": "Range low (µatm)",
            "high": "Range high (µatm)", "verdict": "Verdict"})
        st.download_button("Download every value (CSV)", out.to_csv(index=False),
                           file_name="recent_data_values_all_models.csv")
        glossary("Years withheld (N)", "Value (Shapley value)", "Normalizing", "Uncertainty bar")

# ---- Season removal ----------------------------------------------------------
with tabs[6]:
    S = discover_seasons(results_dir)
    if S.empty:
        st.info(f"No season removal runs found in '{results_dir}' yet. They come from winter_ablation.py "
                "(Results/winter_ablation_areaw and Results/season_ablation_areaw).")
    else:
        st.markdown(
            "**Question:** ships rarely sample the Southern Ocean in winter. How much worse does the estimate get "
            "if one season's measurements in the south were never collected? We retrain without them and "
            "compare the error with the full model. As a check, we also remove the **same number of random "
            "measurements** from other months in the same region (3 random draws). If removing a season hurts "
            "much more than removing random rows, that season's data is special. Error is area-weighted "
            "RMSE in µatm; every climate model is included.")
        c1, c2, c3 = st.columns(3)
        tgt_s = c1.radio("Target region", ["whole_ocean", "biome16"], key="s_t",
                         format_func=lambda t: "Whole ocean" if t == "whole_ocean" else "Southern Ocean subpolar (biome 16)")
        rem_s = c2.radio("Which years' season data is removed", ["Last year", "Last 3 years", "All years"],
                         index=2, key="s_r",
                         help="Last year = 2023 only, scored on 2023. Last 3 years = 2021 to 2023, scored on those "
                              "years. All years = every year, scored on all task years (2008 to 2023).")
        cell_s = c3.radio("Error measured on", ["all", "season"], key="s_c",
                          format_func=lambda c: "All cells" if c == "all" else "Only that season and region's cells",
                          help="'Only that season and region's cells' scores just the months and area that were "
                               "removed, e.g. June to August south of 30°S.")
        V = S[(S["target"] == tgt_s) & (S["removed"] == rem_s) & (S["cells_kind"] == cell_s)]
        if V.empty:
            st.info("No runs for this choice yet.")
        else:
            AVG_S = "All models (average)"
            pick_s = st.selectbox("Climate model for this chart", [AVG_S] + sorted(V["model"].unique()), key="s_model",
                                  help="Show the average over the climate models, or one climate model on its own. The "
                                       "table below always lists every model.")
            avg_s = pick_s == AVG_S
            G = (V if avg_s else V[V["model"] == pick_s]).groupby("season").agg(change=("error_change_uatm", "mean"), low=("error_change_uatm", "min"),
                                        high=("error_change_uatm", "max"), ctrl=("control_mean_change_uatm", "mean"),
                                        rows=("n_removed", "mean"), full=("rmse_full_uatm", "mean"),
                                        models=("model", "nunique")).reset_index()
            order_s = [v for v in SEASONS.values() if v in set(G["season"])] + \
                      sorted(set(G["season"]) - set(SEASONS.values()))
            base_s = alt.Chart(G).encode(y=alt.Y("season:N", sort=order_s, title=None, axis=alt.Axis(labelLimit=320)))
            tips_s = [alt.Tooltip("season", title="Removed"),
                      alt.Tooltip("change", title="Error increase" + (", average" if avg_s else "") + " (µatm)", format=".2f"),
                      alt.Tooltip("ctrl", title="Random removal, average (µatm)", format=".2f"),
                      alt.Tooltip("rows", title="Rows removed" + (" (average)" if avg_s else ""), format=",.0f"),
                      alt.Tooltip("full", title="Error with all data (µatm)", format=".2f")]
            if avg_s:
                tips_s += [alt.Tooltip("low", title="Lowest model", format=".2f"),
                           alt.Tooltip("high", title="Highest model", format=".2f"), alt.Tooltip("models", title="Models")]
            chart_s = alt.layer(
                base_s.mark_bar(cornerRadius=2, height=18, color=HELPS).encode(
                    x=alt.X("change:Q", title="Increase in error when removed (µatm)"), tooltip=tips_s),
                base_s.mark_rule(color="#52514e", strokeWidth=1.5).encode(x="low:Q", x2="high:Q", tooltip=tips_s),
                base_s.mark_tick(color=HURTS, thickness=3, size=22).encode(x="ctrl:Q", tooltip=tips_s),
                alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS).encode(x="x:Q"),
            ).properties(height=46 * len(G) + 40)
            st.altair_chart(chart_s, width="stretch")
            how_to_read(
                "- **Blue bar** = how much the error goes up, " + ("on average over climate models" if avg_s else f"in {pick_s}")
                + ", when that season's measurements are removed. Longer = that data matters more.\n"
                + ("- **Thin dark line** = lowest to highest climate model.\n" if avg_s else "") +
                "- **Orange tick** = removing the same number of random measurements from other months instead. "
                "If the bar is much longer than the tick, that season's data is special, not just 'more data'.\n"
                "- Use 'Only that season and region's cells' to see the local effect; over the whole ocean the "
                "effect is diluted because the removed data is a small slice.")
            st.subheader("Every value")
            tbl = V.pivot_table(index="season", columns="model", values="error_change_uatm", aggfunc="first")
            tbl["Average"] = tbl.mean(axis=1)
            tbl["Random removal, average"] = V.groupby("season")["control_mean_change_uatm"].mean()
            tbl["Rows removed, average"] = V.groupby("season")["n_removed"].mean().round(0)
            st.dataframe(tbl.reindex(order_s).round(2), width="stretch")
            st.caption("Increase in area-weighted RMSE (µatm) when that season's data is removed. Positive = the "
                       "estimate got worse without it. 'Random removal' drops the same number of rows from other "
                       "months in the same region (average of 3 draws).")
            g7 = tbl.reindex(order_s).iloc[0]
            column_guide([
                ("season", "Which months and area were removed from training.", "Chosen for each run."),
                ("Each climate model", "How much worse the estimate gets without that data.",
                 "Error after removing the data minus error of the full model (µatm)."),
                ("Average", "The typical increase in error.", "Mean of the climate model columns."),
                ("Random removal, average", "A fair comparison: is it the season, or just having less data?",
                 "The same number of rows removed at random from other months, 3 times per model, then averaged."),
                ("Rows removed, average", "How much data was taken out.", "Training rows removed, averaged over models."),
            ], f"{order_s[0]}: removing it raises the error by {g7['Average']:.2f} µatm, against "
               f"{g7['Random removal, average']:.2f} for random removal of about {g7['Rows removed, average']:,.0f} rows.")
            st.download_button("Download these values (CSV)", V.drop(columns=["cells_kind"]).to_csv(index=False),
                               file_name=f"season_removal_{tgt_s}_{rem_s.replace(' ', '_').lower()}_{cell_s}.csv")

# ---- Year by year ----------------------------------------------------------
with year_tab:
    show_annual(results_dir)

# ---- Details: combinations -----------------------------------------------
with tabs[7]:
    if runs.empty:
        st.info("No finished Shapley runs yet.")
    else:
        st.markdown("Each value is averaged over random **orders** of adding biomes. This tab lists those orders "
                    "and every combination of biomes the model was trained on, with its error.")
        pick_c = st.selectbox("Climate model and target region", runs["label"], key="coal_pick")
        folder = runs.set_index("label").loc[pick_c, "folder"]
        meta, lookup, perms = load_run(folder)
        names = list(meta["source_names"])
        m0 = int(meta.get("min_coalition_size") or 0)
        st.markdown(f"**Orders used** (the first {m0} biomes in each order are the starting set and get no credit)")
        st.dataframe(pd.DataFrame({
            "Order #": range(1, len(perms) + 1),
            "Starting set": ["; ".join(names[i] for i in p[:m0]) for p in perms],
            "Then added, in this order": [" > ".join(names[i] for i in p[m0:]) for p in perms],
        }), width="stretch", hide_index=True, height=300)
        column_guide([
            ("Order #", "Which random order this is.", f"1 to {len(perms)}, drawn with a fixed random seed."),
            ("Starting set", "Biomes used from the start, with no credit.", f"The first {m0} biomes in the order."),
            ("Then added, in this order", "Biomes added one at a time. Each gets credit for the change in error.",
             "The rest of the order, left to right."),
        ])
        coal = pd.DataFrame([{"Number of biomes": bin(m).count("1"), "Error (µatm)": -s,
                              "Biomes included": "; ".join(names[i] for i in range(len(names)) if m >> i & 1)
                              or "(none: guess the average)"} for m, s in lookup.items()])
        lo, hi = st.slider("Number of biomes in the combination", 0, len(names), (0, len(names)))
        has = st.multiselect("Only combinations that include", names, format_func=plain)
        view = coal[coal["Number of biomes"].between(lo, hi)]
        for s in has:
            view = view[view["Biomes included"].str.contains(s, regex=False)]
        st.markdown(f"**Combinations trained:** showing {len(view):,d} of {len(coal):,d}")
        st.dataframe(view.sort_values(["Number of biomes", "Error (µatm)"]).round(2), width="stretch",
                     hide_index=True, height=350)
        column_guide([
            ("Number of biomes", "How many biomes' data the model was trained on.", "Count of the biomes in the last column."),
            ("Error (µatm)", "How wrong the estimate is with only that data. Lower is better.",
             "RMSE: square the errors on the target region's cells, average them, take the square root."),
            ("Biomes included", "Which biomes' data was used.", "One combination from the random orders."),
        ], f"with no data the error is {-lookup[0]:.2f} µatm. With all {len(names)} biomes it is "
           f"{-lookup[max(lookup)]:.2f} µatm.")
        glossary("Combinations (permutations)", "Minimum combination size")

# ---- Run plots -------------------------------------------------------------
with tabs[8]:
    show_maps(runs, shapley, settings_for)
    if not runs.empty and any((Path(f) / "plots").is_dir() for f in runs.folder):
        st.subheader("Saved run plots")
        st.caption("Charts from the valuation pipeline for one run. They use all 200 orders, so the sliders in the "
                   "sidebar do not change them.")
        PLOT_NOTES = {
            "count_vs_approx_shapley": "Number of measurements vs value (µatm), one dot per biome. If more data always "
                                       "meant more value, the dots would rise from left to right.",
            "negative_approx_shapley_sources": "Biomes whose data increased the error on average (µatm).",
            "cumulative_contribution_curve": "Running total of value (µatm), adding biomes from most to least valuable. "
                                             "The right axis shows it as a fraction.",
            "sampled_utility_vs_coalition_size": "Error with its sign flipped (µatm) against the number of biomes used in "
                                                 "training. Higher is better. The dotted line is guessing the average.",
        }
        pick_p = st.selectbox("Climate model and target region", runs["label"], key="plot_pick")
        pngs = sorted((Path(runs.set_index("label").loc[pick_p, "folder"]) / "plots").glob("*.png"))
        if not pngs:
            st.info("No plots saved for this run.")
        for p in pngs:
            name_p = re.sub(r"^\d+_", "", p.stem)
            st.image(str(p), caption=PLOT_NOTES.get(name_p, name_p.replace("_", " ").capitalize()), width="stretch")
        if pngs and not any("negative" in p.stem for p in pngs):
            st.caption("No biome has a negative value in this run, so there is no negative sources chart.")
