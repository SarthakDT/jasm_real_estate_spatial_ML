# Did TSMC's Kumamoto fab move land prices?

A geospatial study of Japan's two official benchmark land-price surveys around the JASM semiconductor fab that TSMC, Sony and Denso built in Kikuyo, Kumamoto, from 2013 to 2026. Comparable plots elsewhere in Kyushu serve as a comparison group:

- **Chika-Kouji** (地価公示, MLIT L01): valued every January 1
- **Prefectural land price survey** (都道府県地価調査, MLIT L02): valued every July 1 by the prefecture's appraisers

TSMC confirmed the fab in October 2021, so the 2022 valuation is the first after it in both surveys.

![Mean annual price change by distance from the fab, both surveys, with the Kyushu comparison group](docs/figures/distance_bands.png)

**Stakeholder summary:** [notebooks/findings.ipynb](notebooks/findings.ipynb) explains the findings in plain terms, covering what they mean for planners, landowners and investors and the work needed to extend the project.

## Findings in brief

- **Land within 5 km of the fab has appreciated much faster since the announcement.** Against comparable plots elsewhere in Kyushu, its estimated extra price growth after 2021 is ${ring05_primary} a year (95% CI ${ring05_primary_ci}). Across the four pre-specified comparisons below, the figure ranges from +${ring05_low} to +${ring05_high} pp a year. Measured as one 5 km zone against Kyushu (${kyushu_5km}), it is larger than all ${n_placebos} estimates at placebo sites elsewhere in Kyushu.
- **Averaged over everything within ${radius} km, the extra growth is +${headline_low} to +${headline_high} pp a year**, depending on the comparison group and the pre-announcement baseline. This average is less secure. Placebo sites elsewhere in Kyushu produce an estimate at least as large in ${placebo10_larger} of ${n_placebos} cases (randomization p = ${placebo10_p}). The 5–10 km ring adds only +${ring510_low} to +${ring510_high} pp.
- **Beyond 10 km there is no premium.** Against the Kyushu comparison, every ring from 10 to 30 km is negative (${outer_kyushu_low} to ${outer_kyushu_high}). Against the rest of Kumamoto, those rings range from ${outer_kumamoto_low} to ${outer_kumamoto_high}.
- **The premium is fading.** The year-by-year gap peaked at ${es_peak} in ${es_peak_year} and was ${es_last} in ${last_year}. In the July ${last_year} survey it is ${es_last_l02} (95% CI ${es_last_l02_ci}).
- **The trends before the announcement are not perfectly parallel** in either comparison group (see below). The estimates are associations timed with the announcement, not clean causal effects.
- **None of the forecasting models beat the rule "this year's change equals last year's"** in any test, and they never forecast better than it at any of ${n_origins} backtest origins.

The first version of this project reported +3.7 pp within 10 km and called it conservative. That figure is the top of the range: it compares near plots with the rest of Kumamoto using a baseline that includes the post-earthquake dip years, and the dip inflates the estimate.

## What the surveys show

Near-fab plots against comparable land. "Kumamoto urban residential, 10–30 km" is residential land in urbanization-promotion areas, mostly Kumamoto City. The Kyushu comparison plots are defined in the next section.

${groups_table}

From the 2021 to the latest valuation, the median site within 10 km of the fab rose ${cum_near} (${n_cum_near} sites). Over the same years, urban residential sites 10–30 km away rose ${cum_urban}, the Kyushu comparison plots ${cum_kyushu}, and all Kumamoto sites beyond 10 km ${cum_rest}. Growth within 5 km peaked at ${near5_peak} in ${near5_peak_when}; by July ${near5_last_l02_year} it was ${near5_last_l02}.

![Price change 2021-2026](docs/figures/fab_map.png)

## How large is the premium?

A difference-in-differences regression on each plot's annual % price change:

- **Fixed effects:** plot fixed effects (each plot against its own average growth) and survey-by-year fixed effects (each valuation against its survey's market that year)
- **Primary comparison group:** ${n_kyushu_sites} "periurban" sites in the other six Kyushu prefectures, all defined before any results were seen:
  - residential or commercial land
  - in an urbanization-promotion or undivided planning area
  - a 2021 price within the 10th–90th percentile of Kumamoto plots within 10 km of the fab (${control_price_low}–${control_price_high} per m²)
  - Kumamoto plots beyond the treated distance are left out, so local spillovers cannot leak into the comparison
- **Second comparison group:** the rest of Kumamoto (the original design)
- **Earthquake adjustment:** the April 2016 Kumamoto earthquakes (mainshock epicentre 11 km from the fab) depressed nearby prices for years. Plots within 0–10 and 10–20 km of the epicentre get their own effect in the post-earthquake valuations.
- **Baselines:** either all pre-announcement years with the earthquake adjustment, or only the pre-earthquake years plus 2021
- **Data:** ${n_near_sites} sites within 10 km, ${n_obs} plot-years

**Extra annual price growth after 2021, ring by ring** (95% CI clustered by site; bold = positive and significant):

${ring_table}

**Every specification run.** The headline range spans the first two Kyushu rows and the two Kumamoto rows with a credible baseline.

${summary_table}

Notes on these specifications:

- **Dip-years-only baseline.** Comparing only with the post-earthquake years gives ${kyushu_quake_only}, above the ${kyushu_excl_quake} from pre-earthquake years. A depressed baseline inflates the estimate rather than making it conservative.
- **July 2021 valuation.** It was set three months before the confirmation, when the fab was already widely reported. Dropping it gives ${kyushu_no_jul2021}, so some of the rise may have been anticipated.
- **The two surveys** give ${kyushu_l01} (January) and ${kyushu_l02} (July). They are not independent: about 25 sites are valued in both, and July appraisers know the January prices.

**What "the fab" measures.** These estimates cover everything that changed near the fab at the same time:

- suppliers and housing demand
- the February 2024 announcement of a second fab
- Aso Kumamoto Airport's new terminal (March 2023)
- road projects
- Mashiki's reconstruction after the earthquakes

The regression cannot separate them.

## Is it more than noise?

The treated plots all sit in one area, so they share local shocks that site-clustered intervals treat as independent. The regression residuals stay spatially correlated: Moran's I averages ${resid_moran} and is significant in every survey-year. Two further checks:

**Clustering by municipality.** This allows for shocks shared across a town. Only ${n_treated_munis} municipalities contain treated plots, so these intervals are approximate. A wild-cluster bootstrap was tried and dropped: with so few treated clusters it is unreliable, and here it returned p = 0.

${muni_table}

**Placebo fabs.** The same specification was re-estimated around ${n_placebos} placebo "fab" sites drawn from the comparison plots in the other Kyushu prefectures, using only comparison plots. If the real estimate is unusual, few placebos should match it.

- **Within 5 km:** the real estimate is larger than every placebo (p = ${placebo5_p}). The 95th percentile of placebo estimates is ${placebo5_p95}.
- **Within 10 km:** ${placebo10_larger} placebos are at least as large in absolute value (p = ${placebo10_p}), so the 10 km average does not clearly stand out from local variation elsewhere in Kyushu.

![Placebo distribution](docs/figures/placebo_distribution.png)

## Trends before the announcement

![Event study](docs/figures/event_study.png)

The event study estimates the near-vs-comparison gap year by year. Coefficients are relative to 2021, so the 2021 value is zero by construction and says nothing about that year.

- **Against the Kyushu comparison:**
  - 2014 and 2015: near plots grew ${es_kyushu_2014} and ${es_kyushu_2015} faster, while much of Kyushu was still falling.
  - 2016–2020: within ±${es_kyushu_quake_max} pp of the 2021 level.
  - Joint test of zero pre-announcement gaps: ${pretrend_kyushu}.
- **Against the rest of Kumamoto:**
  - 2014 and 2015: ${es_kumamoto_2014} and ${es_kumamoto_2015}, consistent with parallel trends (${pretrend_kumamoto_prequake}).
  - 2016–2020: about ${es_kumamoto_quake_mean} a year. These are the years after the earthquakes, whose epicentre was next to the fab towns.
  - Joint test over all pre-years: ${pretrend_kumamoto}.
- **The July survey alone** against Kyushu: ${pretrend_l02}.

Each comparison group departs from parallel trends in a different period, and the departures are about 1 pp a year or less. The post-announcement gap reached ${es_peak}, several times larger, which is why the results are reported as a range with explicit baselines rather than one number.

## Forecasting models, honestly

The project also trains models to predict each plot's annual price change: Random Forest, XGBoost, and a Random Forest without location features. The original version reported R² = 0.63 from a random train/test split.

Every candidate is trained on the January survey and scored on the same splits. Rows are post-announcement valuations with a previous-year change: ${n_model_rows} January-survey rows, plus ${n_external_rows} July-survey rows for the external tests, which exclude sites valued by both surveys. The table shows each candidate's mean absolute error minus that of persistence ("same as last year"), with a 95% interval from resampling sites; negative means better than persistence.

${model_table}

- **Unseen plots:** Random Forest reaches a higher R² than persistence (${r2_rf_unseen} vs ${r2_persistence_unseen}), so it makes fewer large misses. Its MAE is no better (${rf_unseen_plots} pp, ${rf_unseen_plots_ci}).
- **Same-year information.** In the same-year splits the models learn from other plots' changes in the very year they predict. The nearest-plots baseline gives a simple rule that same information: the mean same-year change of the five nearest training plots. It is far worse than persistence, so the models' near-tie with persistence does not come from that information alone.
- **Unseen areas, the July survey's plots and forecasts:** every model is worse than persistence. Annual changes are strongly spatially correlated (Moran's I ${moran_obs_low}–${moran_obs_high} in every year), so a held-out area is genuinely hard to predict.

**Rolling-origin backtest.** The forecast split above has a single origin. The backtest trains on all years up to each origin and predicts the next year, separately in each survey. Across ${n_origins} origins and ${n_origin_comparisons} model-origin comparisons, a model was significantly better than persistence in ${n_origin_wins} of them.

${backtest_table}

![Backtest](docs/figures/backtest.png)

![Permutation importance](docs/figures/feature_importance.png)

**What the forecast model uses.** On the 2025–26 forecasts:

- **Last year's change:** shuffling it drops ${ablation_model}'s R² by ${imp_lag}.
- **Location** (distance to the fab, latitude and longitude, shuffled together because they carry overlapping information): shuffling drops R² by ${imp_location}.
- **Refitting without location** raises MAE from ${ablation_mae_all} to ${ablation_mae_noloc} pp. Persistence scores ${ablation_mae_persistence}.

Location helps the model, but the model still trails persistence. Permutation importance describes what this model relies on, not what drives land prices.

## Data and validation

- **Sources** (all published under the Japan Public Data License 1.0):
  - **January survey (L01):** MLIT Chika-Kouji, 2019–2026 releases. The price history in the 2021 release extends the pre-announcement period back to 2013, in every prefecture.
  - **July survey (L02):** the prefectural survey, 2015–2026 releases. MLIT publishes no 2014 file, and 2015–2017 are shapefiles only. Forest plots are excluded.
  - **Coverage:** both surveys for Kumamoto and the six other Kyushu prefectures (Fukuoka, Saga, Nagasaki, Oita, Miyazaki, Kagoshima).
  - **NLNI layers:** flood and landslide hazard zones, and administrative boundaries.
  - `data/reference/raw_manifest.json` records the URL and SHA-256 of every downloaded file. `python scripts/download_data.py --verify` checks a local copy against it.
- **Plot linkage:** plots are followed across years with MLIT's official plot numbers and the previous-year number each record carries. MLIT renumbers plots and reuses numbers when it replaces a site; replaced sites (site status 4 or 5) start a new history. Matching on rounded coordinates, as the first version did, silently lost 63 of 1,712 January-survey transitions.
- **Checked against MLIT's own figures:** both surveys publish each plot's official change rate. The computed change matches it exactly in every case, in all seven prefectures, using MLIT's rounding, and stage 1 stops if any does not.
- **Sites in both surveys:** about 25 Kumamoto sites are valued in both January and July. They are paired by location (within 10 m), checked against MLIT's common-point flag, and treated as one site.
- **One source of truth:** stage 1 writes a single price table (`plot_prices.parquet`) that every later stage reads.

More detail is in [docs/methods.md](docs/methods.md).

## Limitations

- Benchmark prices are appraisals, not transactions, and appraisers see last year's value. Changes are smoother and more persistent than market prices.
- There are ${n_sites_05} sites within 5 km of the fab across both surveys, so the estimates closest to the fab have wide intervals.
- "Near the fab" is defined by straight-line distance, and the fab arrived together with other investment (listed above).
- Pre-announcement trends are not perfectly parallel in either comparison group.

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate          # or: source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py      # fetch the MLIT files into data/raw/ (about 140 datasets)
python main.py --all                 # run all five stages
python scripts/render_docs.py        # regenerate this README from docs/README.template.md
python notebooks/build_findings.py   # rebuild the stakeholder notebook
pytest                               # unit tests; data-dependent tests skip without data/raw/
streamlit run dashboard.py           # interactive dashboard
```

This README is generated: every number in it comes from the pipeline outputs via `src/report.py`, which also checks that each qualitative claim (for example "larger than every placebo") still holds. Edit `docs/README.template.md`, not this file.

| Stage | Module | Output |
|---|---|---|
| 1. Load | `src/load_data.py`, `src/data_sources/` | one price table for both surveys and all seven prefectures, linked by MLIT plot number and reconciled with MLIT's published rates |
| 2. Features | `src/features.py` | annual % change, last year's change, distance to the fab, MLIT plot attributes, hazard flags (Kumamoto) |
| 3. Models | `src/train.py`, `src/backtest.py` | `model_comparison.csv` with intervals against persistence; rolling-origin `backtest.csv` |
| 4. Forecast errors | `src/evaluate.py` | errors by municipality and year, grouped permutation importance, location ablation, residual Moran's I |
| 5. Fab impact | `src/fab_impact.py`, `src/fab_inference.py` | distance bands, difference-in-differences, event studies, municipality clustering, placebo test, figures |
