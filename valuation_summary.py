"""
valuation_summary.py
--------------------
One function call per (experiment, task) that:
  1. loads valuation.csv from the 5 model folders,
  2. computes the norm-alt values per model (shapley / max shapley of that model),
  3. builds a table: biome | per-model norm-alt | mean | std,
  4. draws a 2-panel figure (mean map + std map) with the task biome(s) in yellow,
  5. saves the table (csv) and figure to the Results folder.

Folder naming it expects (valuation.csv inside each):
    <results_dir>/<prefix>_<model>_<task>/valuation.csv
    e.g. Results/testv3_XGB_syn1Map_GFDL_r1_biome11/valuation.csv
         prefix = "testv3_XGB_syn1Map", model = "GFDL_r1", task = "biome11"

Usage (in a notebook):
    from valuation_summary import valuation_summary, load_biomes
    biomes = load_biomes()                       # once per session
    table, fig = valuation_summary("testv3_XGB", "biome11", biomes=biomes)

    # loop over tasks for one experiment
    for task in ["biome11", "biome16", "biome56", "biomes_all"]:
        valuation_summary("testv3_XGB_syn1Map", task, biomes=biomes)
"""

import os
import re
import warnings

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# USER SETTINGS (edit these defaults, or override per call)
# ----------------------------------------------------------------------------
DEFAULT_RESULTS_DIR = "/home/jovyan/Data_valuation/Tanish_work/Results"
BIOME_ZARR = "gs://leap-persistent/fayamanda/Biomes/global_mean_biomes.zarr"

# folder token -> short column name (these 5 are fixed)
MODELS = {
    "CanESM_r5": "can5",
    "CESM_r10": "cesm10",
    "CESM-WACCM_r2": "cesm_wacc2",
    "GFDL_r1": "gfdl1",
    "MPI_r12": "mpi12",
}

# "source" acronym in valuation.csv -> biome number (from your notebook)
BIOME_DICT = {
    "NP ICE": 1, "NP SPSS": 2, "NP STSS": 3, "NP STPS": 4, "Pac EQU": 5, "SP STPS": 7,
    "NA ICE": 8, "NA SPSS": 9, "NA STSS": 10, "NA STPS": 11, "Atl EQU": 12, "SA STPS": 13,
    "IND": 14, "SO STSS": 15, "SO SPSS": 16, "SO ICE": 17,
}

# task suffix of the folder name -> biome IDs to outline in yellow
# (biome56 = east + west equatorial Pacific; "all" tasks outline nothing)
TASK_BIOMES = {
    "biome11": [11],
    "biome16": [16],
    "biome56": [5, 6],
    "biomesall": [],
}
# readable names for figure titles
TASK_LABELS = {
    "biome11": "NAtl STPS (biome 11)",
    "biome16": "SOcn SPSS (biome 16)",
    "biome56": "Pac Equ (biomes 5+6)",
    "biomesall": "all biomes",
}

# default plot styles (editable per call via mean_kwargs / std_kwargs)
MEAN_STYLE = dict(cmap="cmo.curl_r", vmin=-1.5, vmax=1.5, cbar_lims=(-1, 1), cbar_ticks=None)
STD_STYLE = dict(cmap="cmo.ice_r", vmin=0, vmax=0.25, cbar_lims=None, cbar_ticks=None)


# ----------------------------------------------------------------------------
# DATA SIDE (pandas/numpy only)
# ----------------------------------------------------------------------------
def _task_key(task):
    """'biomes_all' / 'biomesall' / 'BIOME11' -> normalized key like 'biomesall' / 'biome11'."""
    return task.lower().replace("_", "")


def _task_biomes(task, override=None):
    if override is not None:
        return list(override)
    key = _task_key(task)
    if key in TASK_BIOMES:
        return TASK_BIOMES[key]
    m = re.fullmatch(r"biome(\d+)", key)
    if m:
        warnings.warn(f"Task '{task}' not in TASK_BIOMES; assuming single biome {int(m.group(1))}. "
                      "Pass yellow_biomes=[...] to override.")
        return [int(m.group(1))]
    raise ValueError(f"Can't work out which biomes belong to task '{task}'. "
                     "Add it to TASK_BIOMES or pass yellow_biomes=[...].")


def _find_csv(results_dir, prefix, model_token, task, csv_name):
    """Look for the folder, trying both 'biomesall' and 'biomes_all' spellings."""
    spellings = [task]
    if _task_key(task) == "biomesall":
        spellings += ["biomes_all", "biomesall"]
    tried = []
    for sp in dict.fromkeys(spellings):  # unique, keep order
        path = os.path.join(results_dir, f"{prefix}_{model_token}_{sp}", csv_name)
        tried.append(path)
        if os.path.exists(path):
            return path
    return None, tried


def norm_alt(values):
    """norm-alt: divide every value by the column's max (positive) value, so max -> +1
    and a value of -max would be -1. Same as your notebook's *_norm_alt columns."""
    max_pos = values.max()
    if not (max_pos > 0):
        warnings.warn("Max shapley value is <= 0; norm-alt is undefined, returning NaN.")
        return values * np.nan
    return values / max_pos


def load_task_table(prefix, task, results_dir=DEFAULT_RESULTS_DIR, ddof=1,
                    on_missing="raise", csv_name="valuation.csv"):
    """
    Build the per-task table: biome, biome_name, <model>_norm_alt (x5), mean_norm_alt, std_norm_alt.

    ddof : 1 = sample std (pandas default, what your notebook used); 0 = population std.
    on_missing : "raise" (default) stops if a model folder is missing;
                 "skip" warns and computes mean/std from the models that exist.
    """
    per_model = []
    missing = []
    for token, short in MODELS.items():
        found = _find_csv(results_dir, prefix, token, task, csv_name)
        if isinstance(found, tuple):  # not found
            missing.append((token, found[1]))
            continue
        df = pd.read_csv(found)
        # find the 'source' / 'shapley' columns regardless of capitalization
        cols = {c.lower(): c for c in df.columns}
        for needed in ("source", "shapley"):
            if needed not in cols:
                raise KeyError(f"{found} has no '{needed}' column. Columns: {list(df.columns)}")
        df = df[[cols["source"], cols["shapley"]]].rename(
            columns={cols["source"]: "source", cols["shapley"]: "shapley"})
        df["source"] = df["source"].astype(str).str.strip()
        unknown = sorted(set(df["source"]) - set(BIOME_DICT))
        if unknown:
            raise ValueError(f"{found}: 'source' values not in BIOME_DICT: {unknown}")
        df["biome"] = df["source"].map(BIOME_DICT)
        df[f"{short}_norm_alt"] = norm_alt(df["shapley"])
        per_model.append(df[["biome", f"{short}_norm_alt"]])

    if missing:
        msg = "Missing model folders:\n" + "\n".join(
            f"  {tok}: tried {tried}" for tok, tried in missing)
        if on_missing == "raise":
            raise FileNotFoundError(msg)
        warnings.warn(msg + "\nContinuing with the models that were found.")
    if not per_model:
        raise FileNotFoundError("No model folders found at all.")

    table = per_model[0]
    for nxt in per_model[1:]:
        table = table.merge(nxt, on="biome", how="outer")
    table = table.sort_values("biome").reset_index(drop=True)

    model_cols = [c for c in table.columns if c.endswith("_norm_alt")]
    table["mean_norm_alt"] = table[model_cols].mean(axis=1)
    table["std_norm_alt"] = table[model_cols].std(axis=1, ddof=ddof)

    names = {v: k for k, v in BIOME_DICT.items()}
    table.insert(1, "biome_name", table["biome"].map(names))
    table.attrs["n_models"] = len(model_cols)
    return table


# ----------------------------------------------------------------------------
# MAP SIDE (xarray / cartopy / cmocean; imported lazily so the data side works without them)
# ----------------------------------------------------------------------------
def load_biomes(path=BIOME_ZARR):
    """Load the biome DataArray exactly as in your notebook (6 -> 5, transposed)."""
    import xarray as xr
    da = xr.open_dataset(path, engine="zarr")
    biomes = da.Biomes
    biomes = xr.where(biomes == 6, 5, biomes)  # merges the two Pacific equatorial biomes
    return biomes.transpose()


def _draw_map(fig, ax, biome_da, table, value_col, title, cmap, vmin, vmax,
              cbar_lims, cbar_ticks, yellow_biomes, yellow_color, cbar_label):
    """Same drawing logic as your generate_biome_shapley_map, but onto a given axis."""
    import xarray as xr
    import matplotlib.colors as mcolors
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from scipy.ndimage import binary_dilation
    try:
        import cmocean  # noqa: F401  (registers 'cmo.*' colormaps)
    except ImportError:
        pass

    lon_name = [c for c in biome_da.coords if "lon" in c.lower()][0]
    lat_name = [c for c in biome_da.coords if "lat" in c.lower()][0]
    lon_vals = biome_da[lon_name].values
    lat_vals = biome_da[lat_name].values

    sub = table[["biome", value_col]].dropna()
    results_da = xr.full_like(biome_da, np.nan, dtype=float)
    for b_id, val in zip(sub["biome"].astype(int), sub[value_col].astype(float)):
        results_da = results_da.where(biome_da != b_id, val)

    if biome_da.attrs.get("offline"):
        # The local grid already masks land. Avoid downloading Natural Earth on the server.
        ax.set_global()
        ax.set_facecolor("#56636b")
    else:
        ax.add_feature(cfeature.LAND, facecolor="#555555", zorder=2)
        ax.add_feature(cfeature.COASTLINE, edgecolor="#666666", linewidth=0.5, zorder=3)
        ax.add_feature(cfeature.OCEAN, facecolor="none", zorder=0)

    im = results_da.plot(ax=ax, transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax,
                         cmap=cmap, add_colorbar=False, zorder=1)
    ax.set_title(title, fontsize=12, fontweight="bold")

    # biome perimeters: black, or yellow for the task biome(s)
    biome_matrix = biome_da.values
    unique_biomes = np.unique(biome_matrix[~np.isnan(biome_matrix)])
    black = np.zeros_like(biome_matrix, dtype=bool)
    yellow = np.zeros_like(biome_matrix, dtype=bool)
    for b_id in unique_biomes:
        single = biome_matrix == b_id
        edge = binary_dilation(single) & ~single & ~np.isnan(biome_matrix)
        if int(b_id) in yellow_biomes:
            yellow |= edge
        else:
            black |= edge
    if black.any():
        ax.pcolormesh(lon_vals, lat_vals, np.where(black, 1.0, np.nan),
                      cmap=mcolors.ListedColormap(["black"]),
                      transform=ccrs.PlateCarree(), zorder=4)
    if yellow.any():
        ax.pcolormesh(lon_vals, lat_vals, np.where(yellow, 1.0, np.nan),
                      cmap=mcolors.ListedColormap([yellow_color]),
                      transform=ccrs.PlateCarree(), zorder=5)

    ax.gridlines(draw_labels=False, color="gray", alpha=0.15, linestyle="--")

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.06,
                        shrink=0.75, ticks=cbar_ticks)
    cbar.set_label(cbar_label, fontsize=11)
    cbar.ax.tick_params(labelsize=9)
    if cbar_lims is not None:
        cbar.ax.set_xlim(cbar_lims[0], cbar_lims[1])
    return im


# ----------------------------------------------------------------------------
# MAIN ENTRY POINT
# ----------------------------------------------------------------------------
def valuation_summary(prefix, task, results_dir=DEFAULT_RESULTS_DIR, biomes=None,
                      out_dir=None, save=True, fig_formats=("pdf",),
                      mean_kwargs=None, std_kwargs=None, ddof=1,
                      yellow_biomes=None, yellow_color="yellow",
                      layout="vertical", figsize=None, title_label=None,
                      on_missing="raise", csv_name="valuation.csv", make_figure=True):
    """
    Parameters
    ----------
    prefix : str
        Everything in the folder name before the model, e.g. "testv3_XGB",
        "testv3_XGB_syn1Map", "testv2_Params400", or an NN experiment prefix.
    task : str
        Folder-name suffix: "biome11", "biome16", "biome56", "biomes_all" (or "biomesall").
    results_dir : str
        Folder containing all the experiment folders.
    biomes : xr.DataArray, optional
        Output of load_biomes(). If None, it is loaded (slow; pass it in for loops).
    out_dir : str, optional
        Where to save. Default: <results_dir>/summaries
    mean_kwargs, std_kwargs : dict, optional
        Override any of cmap, vmin, vmax, cbar_lims, cbar_ticks for the mean / std panel.
    ddof : int
        1 = sample std (default, matches pandas/your notebook), 0 = population std.
    yellow_biomes : list[int], optional
        Override which biomes get the yellow outline (default comes from the task).
    layout : "vertical" (mean above std) or "horizontal" (side by side).
    make_figure : bool
        False = only build/save the table (works without xarray/cartopy).

    Returns
    -------
    (table, fig)   fig is None if make_figure=False
    """
    table = load_task_table(prefix, task, results_dir=results_dir, ddof=ddof,
                            on_missing=on_missing, csv_name=csv_name)
    n_models = table.attrs.get("n_models", len(MODELS))

    out_dir = out_dir or os.path.join(results_dir, "summaries")
    base = f"{prefix}_{_task_key(task)}_norm_alt"
    if save:
        os.makedirs(out_dir, exist_ok=True)
        table.to_csv(os.path.join(out_dir, f"{base}_table.csv"), index=False)

    fig = None
    if make_figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        mpl.rcParams["pdf.fonttype"] = 42  # editable text in PDF/SVG
        mpl.rcParams["ps.fonttype"] = 42

        if biomes is None:
            biomes = load_biomes()
        outline = _task_biomes(task, yellow_biomes)
        label = title_label or TASK_LABELS.get(_task_key(task), task)

        mstyle = {**MEAN_STYLE, **(mean_kwargs or {})}
        sstyle = {**STD_STYLE, **(std_kwargs or {})}

        nrows, ncols = (2, 1) if layout == "vertical" else (1, 2)
        # figsize = figsize or ((12, 6) if layout == "vertical" else (12, 6))
        figsize = figsize or ((10, 11) if layout == "vertical" else (8, 6))
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                                 subplot_kw={"projection": ccrs.Robinson(central_longitude=200)},
                                 constrained_layout=True)
        ax_mean, ax_std = axes

        _draw_map(fig, ax_mean, biomes, table, "mean_norm_alt",
                  f"Mean of {n_models} models, norm-alt, Task = {label}",
                  yellow_biomes=outline, yellow_color=yellow_color,
                  cbar_label="Mean norm-alt Shapley value", **mstyle)
        _draw_map(fig, ax_std, biomes, table, "std_norm_alt",
                  f"Std of {n_models} models, norm-alt, Task = {label}",
                  yellow_biomes=outline, yellow_color=yellow_color,
                  cbar_label="Std of norm-alt Shapley value", **sstyle)
        fig.suptitle(prefix, fontsize=10, color="gray")

        if save:
            for ext in fig_formats:
                fig.savefig(os.path.join(out_dir, f"{base}_maps.{ext}"),
                            dpi=300, bbox_inches="tight")
    return table, fig


# ----------------------------------------------------------------------------
# SINGLE-MODEL VERSION (no averaging; works when only 1-2 models have been run)
# ----------------------------------------------------------------------------
def valuation_single(prefix, task, model, results_dir=DEFAULT_RESULTS_DIR, biomes=None,
                            out_dir=None, save=True, fig_formats=("pdf",),
                            style_kwargs=None, yellow_biomes=None, yellow_color="yellow",
                            figsize=(12, 6), title_label=None,
                            csv_name="valuation.csv", make_figure=True):
    """
    Norm-alt map + table for ONE model.

    model : folder token ("CanESM_r5", "CESM_r10", "CESM-WACCM_r2", "GFDL_r1", "MPI_r12")
            or the short name ("can5", "cesm10", "cesm_wacc2", "gfdl1", "mpi12").
    style_kwargs : override cmap, vmin, vmax, cbar_lims, cbar_ticks (defaults = MEAN_STYLE).
    Other arguments are the same as valuation_summary.

    Returns (table, fig). Table columns: biome, biome_name, shapley (raw), norm_alt.
    Saved to <results_dir>/summaries/ with the model name in the filename.
    """
    short_to_token = {v: k for k, v in MODELS.items()}
    if model in MODELS:
        token = model
    elif model in short_to_token:
        token = short_to_token[model]
    else:
        raise ValueError(f"Unknown model '{model}'. Use one of {list(MODELS)} or {list(short_to_token)}.")

    found = _find_csv(results_dir, prefix, token, task, csv_name)
    if isinstance(found, tuple):
        raise FileNotFoundError(f"No {csv_name} for {token}. Tried: {found[1]}")

    df = pd.read_csv(found)
    cols = {c.lower(): c for c in df.columns}
    for needed in ("source", "shapley"):
        if needed not in cols:
            raise KeyError(f"{found} has no '{needed}' column. Columns: {list(df.columns)}")
    df = df[[cols["source"], cols["shapley"]]].rename(
        columns={cols["source"]: "source", cols["shapley"]: "shapley"})
    df["source"] = df["source"].astype(str).str.strip()
    unknown = sorted(set(df["source"]) - set(BIOME_DICT))
    if unknown:
        raise ValueError(f"{found}: 'source' values not in BIOME_DICT: {unknown}")
    df["biome"] = df["source"].map(BIOME_DICT)
    df["norm_alt"] = norm_alt(df["shapley"])
    table = df.sort_values("biome").reset_index(drop=True)
    table = table.rename(columns={"source": "biome_name"})[["biome", "biome_name", "shapley", "norm_alt"]]

    out_dir = out_dir or os.path.join(results_dir, "summaries")
    base = f"{prefix}_{token}_{task}_norm_alt"
    if save:
        os.makedirs(out_dir, exist_ok=True)
        table.to_csv(os.path.join(out_dir, f"{base}_table.csv"), index=False)

    fig = None
    if make_figure:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        import cartopy.crs as ccrs
        mpl.rcParams["pdf.fonttype"] = 42
        mpl.rcParams["ps.fonttype"] = 42

        if biomes is None:
            biomes = load_biomes()
        outline = _task_biomes(task, yellow_biomes)
        label = title_label or TASK_LABELS.get(_task_key(task), task)
        style = {**MEAN_STYLE, **(style_kwargs or {})}

        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True,
                               subplot_kw={"projection": ccrs.Robinson(central_longitude=200)})
        _draw_map(fig, ax, biomes, table, "norm_alt",
                  f"{token}, norm-alt, Task = {label}",
                  yellow_biomes=outline, yellow_color=yellow_color,
                  cbar_label="Norm-alt Shapley value", **style)
        fig.suptitle(prefix, fontsize=10, color="gray")
        if save:
            for ext in fig_formats:
                fig.savefig(os.path.join(out_dir, f"{base}_map.{ext}"), dpi=300, bbox_inches="tight")
    return table, fig


def dashboard_table(values):
    """Align source codes across the runs selected in the explorer."""
    table = pd.DataFrame(values).rename_axis("biome_name")
    unknown = set(table.index) - set(BIOME_DICT)
    if unknown:
        raise ValueError(f"Unmapped source codes: {sorted(unknown)}")
    normalized = table.apply(norm_alt)
    if normalized.isna().all().any():
        raise ValueError("Each model needs a positive value. Try more permutations.")
    result = normalized.add_suffix("_norm_alt")
    if len(table.columns) == 1:
        result.columns = ["norm_alt"]
        result.insert(0, "shapley", table.iloc[:, 0])
    else:
        result["n_models"] = normalized.count(axis=1)
        result["mean_norm_alt"] = normalized.mean(axis=1)
        result["std_norm_alt"] = normalized.std(axis=1, ddof=1)
    result = result.reset_index()
    result.insert(0, "biome", result.biome_name.map(BIOME_DICT))
    return result.sort_values("biome").reset_index(drop=True)


def dashboard_figure(table, title, targets):
    """Render the supplied norm-alt maps using a local one-degree biome grid."""
    from pathlib import Path
    import xarray as xr
    import cartopy.crs as ccrs
    from matplotlib.figure import Figure

    with np.load(Path(__file__).with_name("biomes_1deg.npz")) as grid:
        ids = grid["biomes"]
    biomes = xr.DataArray(
        np.where(ids, ids, np.nan),
        coords={"lat": np.arange(180) - 89.5, "lon": np.arange(360) - 179.5},
        dims=["lat", "lon"], attrs={"offline": True},
    )
    if "norm_alt" in table:
        panels = [("norm_alt", "Normalized Shapley value", MEAN_STYLE)]
    else:
        panels = [("mean_norm_alt", "Mean normalized Shapley value", MEAN_STYLE),
                  ("std_norm_alt", "Standard deviation across models", STD_STYLE)]
    fig = Figure(figsize=(7.6 * len(panels), 5.1))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.82, bottom=0.14, wspace=0.04)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for i, (col, label, style) in enumerate(panels, 1):
        ax = fig.add_subplot(1, len(panels), i, projection=ccrs.Robinson(central_longitude=200))
        # Use the original palettes with limits that include all displayed values.
        bound = max(0.25 if col == "std_norm_alt" else 1.0, float(table[col].abs().max()))
        opts = dict(style, vmin=0 if col == "std_norm_alt" else -bound, vmax=bound, cbar_lims=None)
        _draw_map(fig, ax, biomes, table, col, label, yellow_biomes=targets,
                  yellow_color="#ffdf00", cbar_label="Dimensionless", **opts)
    return fig
