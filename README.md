# Ocean CO₂ Data Valuation

Which ship observations help reconstruct surface ocean CO₂ where ships did not sample? This Streamlit dashboard explores that question across five climate model testbeds. It uses saved results, so you can compare regions, sampling periods and seasons without retraining XGBoost.

## Run locally

From a terminal with Python 3.11 installed, run the following commands on macOS or Linux.

```bash
git clone https://github.com/OceanCarbon-LDEO-Columbia/Ocean-CO2-Data-Valuation.git
cd Ocean-CO2-Data-Valuation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run shapley_explorer_app.py
```

Open [localhost:8501](http://localhost:8501) and select **Start here**. Press Ctrl+C in the terminal to stop the app.

## Run on LEAP JupyterHub

Open a JupyterLab terminal in the repository root. With the dependencies installed in the active Python environment, run the following command.

```bash
python -m streamlit run shapley_explorer_app.py \
  --server.port 8501 --server.headless true --server.address 127.0.0.1 \
  -- --results Results --withholding Withholding
```

Keep the terminal running. In the browser, replace the part of your JupyterLab URL after `/user/<username>/` with `proxy/8501/`. The server runs on LEAP, so your laptop's localhost address will not reach it.

## Explore the results

- **Full record.** Select **By ocean area** for the global runs or **Unweighted** for biomes 11 and 16. Compare starting sizes 0 and 5 with the same target and weighting. At 0, every source receives credit. At 5, the first five sources in each order form a starting group and only later additions receive credit.
- **Missing recent data.** The model keeps the observations outside a selected window in every fit. Compare the error with that base alone against the error after adding recent observations. The alternate-year experiment selects 2019, 2021 and 2023 while retaining 2020 and 2022.
- **Season removal.** Compare the effect of removing one season's observations with removing the same number of observations from other months in the eligible region and years.

A **source** is a group of training observations. A **target** is where reconstruction error is measured. The standard runs estimate Shapley values using 200 sampled orders. A positive value means that adding the source reduced root mean squared error (RMSE) on average. A contribution of +1 µatm means an average reduction of 1 µatm across credited orders.

The testbeds are CESM2 r10, CESM2-WACCM r2, MPI-ESM1-2-LR r12, GFDL-ESM4 r1 and CanESM5 r5. The climate simulations provide reference values and the SOCAT sampling pattern determines which grid cell months are treated as observed.

## Change or add results

In the sidebar, set **Shapley results folder** to the parent of the individual experiment folders. **Missing-data results folder** is a separate input for the older testbed analysis. Paths refer to the machine running Streamlit.

| Included results | Expected files relative to the selected folder |
|---|---|
| 30 full-record runs | `<run>/approx_meta.json` and `<run>/approx_scores.npz` |
| 75 withholding summaries | `<run>/withhold_summary.json`. Keep `fixed_base_meta_*.json` and `approx_scores.npz` alongside it for interval calculations. |
| 30 seasonal summaries | `winter_ablation_areaw/<model>/summary.csv` or `season_ablation_areaw/<season>/<model>/summary.csv` |
| Older testbed analysis | `partB_withholding_deltas.csv` and optional `partA_error_by_year.csv` under `Withholding/` |

If a new run is missing, check the weighting and starting size filters, then clear the Streamlit cache or restart the app. The full-record scores summarize the evaluation period. They do not contain annual Shapley values.

## Deployment and scope

For [Streamlit Community Cloud](https://share.streamlit.io/), select this repository, branch `main` and entry point `shapley_explorer_app.py`. Keep the results directories beside the entry point.

This repository contains the explorer and saved results. Reproducing the training runs requires the separate valuation pipeline and model inputs.

## Year by year

Open **Year by year** to see the error of the reconstruction in each year from 2008 to 2023. Choose a target and RMSE, bias or error removed. The model is trained once on all years and then scored separately for each year. The tab reports a straight line trend for each climate model.

The values come from `Results/min0_annual_endpoints.csv` (5 models, 3 targets, 16 years). Error removed compares against one fixed guess, the average of the training data. That guess fits later years less well, so a rising line does not show that ship data became more valuable. The file contains no annual Shapley values.

## Biome maps

Open **Biome maps** and choose **By ocean area** in the sidebar for the global target or **Unweighted** for biomes 11 and 16. Select a single climate model or **Across models**. The maps use the current permutation and minimum coalition size settings. Download the figure as a PNG or its values as a CSV.

The maps use [valuation_summary.py](valuation_summary.py) to divide each source value by that model's largest positive Shapley value. The two panels show the mean and sample standard deviation of those normalized values across models. A yellow outline marks a regional target. Gray indicates land or missing values.

The bundled one-degree grid in `biomes_1deg.npz` comes from the project's `biomes_lat_lon_source.csv` lookup, with biomes 5 and 6 combined. The dashboard requires no LEAP credentials to draw maps.

## Saved run plots

Below the maps, **Saved run plots** shows the pipeline's charts for one run: measurement count against value, negative sources, cumulative contribution and score against the number of biomes. They are stored in `Results/<run>/plots/` and were drawn from the saved scores with the plotting function in the valuation pipeline. A run with no negative values has no negative sources chart.
