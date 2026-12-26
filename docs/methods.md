# Methods

How the numbers in the README are produced, and the choices behind them. Results are not repeated here: the README is generated from the pipeline outputs (`scripts/render_docs.py`), so it always shows the current numbers.

## Data

**MLIT Chika-Kouji (地価公示, L01), 2019–2026 releases.** Each release lists benchmark plots with a price per m² valued as of January 1. Records also carry the plot's attributes and a price history back to 1983. The GeoJSON column layout changed twice, in 2022 and 2024. `config._SCHEMA` maps each era's property keys to canonical names. Every mapping was checked against the element names in that era's GML file and against value ranges in all eight years.

| Field | Used for |
|---|---|
| Plot number (municipality, land-use code, serial), previous year's number, site status | linking plots across years |
| Price, published year-on-year change rate | target and validation |
| Lot area, road width, nearest-station distance, floor-area and building-coverage ratios | model features |
| Land-use category (用途区分), zoning (用途地域), planning area (都市計画区域) | model features (ordinal codes); comparison-group definition |
| Price history and "selected year" flags | the pre-2019 baseline for the fab-impact analysis, in every prefecture |

**MLIT prefectural land price survey (都道府県地価調査, L02), 2015–2026 releases.** Valued July 1 by each prefecture. Notes on the files:

- **Missing years and formats.** MLIT publishes no 2014 file, and 2015–2017 are shapefiles only (read as cp932).
- **Four column layouts:** 2015–16, 2017–20, 2021–25 and 2026. They were mapped by pairing 120 records per year between the GML (which names each field) and the GeoJSON or shapefile, then checked against value ranges in all twelve years. The schema is `config._L02_SCHEMA`.
- **Fields missing from 2015–16.** Zoning and planning area are absent, so stage 2 takes them from the plot's next record.
- **Forest plots** (land-use code 020) are dropped: the January survey has none.
- **Price history not used.** The history columns' "selected year" flags are truncated in these files, so the history cannot be checked for site changes. The pre-announcement period comes from the linked yearly files instead.

**Prefectures.** Both surveys are loaded for Kumamoto (43) and the six other Kyushu prefectures: Fukuoka (40), Saga (41), Nagasaki (42), Oita (44), Miyazaki (45) and Kagoshima (46). Their column schemas are identical to Kumamoto's. Municipality names are validated for Kumamoto only; elsewhere each record's municipality code must carry its prefecture's prefix, and coordinates must fall in a coarse Kyushu box (which reaches Tsushima at 34.7°N).

**NLNI layers:** A31 flood inundation depth (FY2012) and A33 landslide warning zones (FY2018), joined to Kumamoto plots by point-in-polygon. Unknown flood-depth codes raise an error instead of silently becoming "no risk". N03 administrative boundaries (2023) are used for the map.

**Downloads.** `scripts/download_data.py` fetches everything from https://nlftp.mlit.go.jp/ksj/:

- It checks that each dataset's required files are present, not just that its folder is non-empty.
- It retries failed downloads and extracts through a staging folder.
- It records the URL and SHA-256 of every file in `data/reference/raw_manifest.json`. `--verify` checks a local copy against the manifest.

## Linking plots across years

A plot's `plot_id` is its official number in the first year it appears, plus that year (for example `43404-000-002/2019`). Each later record inherits the id of the record its previous-year number points to.

- **Continuing plots** link every year.
- **Renumbered plots** keep their history through the previous-number field.
- **Replaced sites** (site status 4 or 5) have a blank previous number, so they start a new history, even when MLIT reuses the old plot number. Validation fails if a linked record carries a replaced-site status.

Matching on rounded coordinates instead lost 63 of 1,712 Kumamoto transitions. Many were at the 2024 change from the JGD2000 to the JGD2011 datum, which moves coordinates in the fifth decimal place.

The July survey is linked the same way; its plot ids are prefixed `L02:`.

**Validation.** Every computed annual change is compared with MLIT's published change rate, using MLIT's rounding (one decimal place, halves away from zero). Stage 1 stops if any rate fails to match, in any prefecture or survey, or if a linked record in a year with published rates has no rate. For the July survey this check also verifies the column mapping. MLIT's L01 price history agrees with the yearly files wherever the two overlap. The checks are in `src/data_sources/land_price_survey.py` and `tests/test_mlit_consistency.py`.

**One source of truth.** Stage 1 writes `data/processed/plot_prices.parquet`: one row per survey, prefecture, plot and year, with price, attributes, coordinates and site id. The L01 price history for 2013–2018 is included for every prefecture. Stage 5 reads only this table.

## Sites valued by both surveys

About 25 Kumamoto sites are valued in both January and July (MLIT's "common points", 共通地点). An L02 plot is paired with the L01 plot within 10 m of it in the same calendar year, and the pairs are checked against MLIT's own common-point flag. Pairing runs within each prefecture.

- **Why 10 m.** Flagged pairs agree to 0.01 m in 2019 but drift up to ~7 m apart later, as each survey revises its coordinates. In Kumamoto, no L02 record lies between 10 and 50 m from an L01 site, so the threshold is unambiguous.
- **What pairing changes.** A paired L02 plot gets the L01 plot's `site_id`, so the site is one cluster in the regressions.

The two surveys are therefore not independent: they share these sites, and July appraisers know the January prices.

## Timing of the announcement

TSMC confirmed the Kumamoto fab in October 2021. January-survey valuations are as of January 1 and July-survey valuations as of July 1, so in both surveys 2021 is the last valuation before the announcement and 2022 the first after. The July 2021 valuation came three months before confirmation, when the fab was already widely reported, so one specification drops it as possibly anticipatory.

Phase 2 (a second fab) was announced in February 2024. The first valuations after it are July 2024 and January 2025, and they are marked on the figures. They are part of the post-announcement period, not a separate treatment.

## Fab impact (`src/fab_impact.py`, `src/fab_inference.py`)

**Panel.** Annual % price change per plot, both surveys:

- **January survey:** 2014–2026 in every prefecture. Changes up to 2019 use the price history in the 2021 release, kept only for years in which the site was a benchmark.
- **July survey:** 2016–2026 everywhere (2015 is the first base year).

Distances are straight-line distances in JGD2011 / Japan Plane Rectangular CS II (EPSG:6670), from each plot's latest location.

**The specifications below were fixed before any results were seen**, to avoid choosing among them after the fact. They are defined in `SUMMARY_SPECS`, `RING_SPECS` and `EVENT_STUDY_SPECS`.

**Difference-in-differences.**

    pct_change[i,t] = β · near[i] · post[t] + quake terms + plot[i] + survey_year[s,t] + ε

- **`near`:** a Kumamoto plot within 10 km of the fab. **`post`:** valuation year 2022 or later.
- **Plot fixed effects** absorb each plot's average growth.
- **Survey-by-year fixed effects** absorb each survey's market swings in each year.
- **β** is the average extra annual growth near the fab after the announcement, relative to the comparison group and to the baseline years.
- **Estimation:** pyfixest (`feols` with absorbed fixed effects). It reproduces the earlier dummy-variable OLS exactly (`tests/test_fab_impact.py`).
- **Standard errors** are clustered by site, so a site valued in both surveys is one cluster.

**Comparison groups.**

- **Kyushu (primary):** "periurban" plots in the six other Kyushu prefectures:
  - residential or commercial land use;
  - in an urbanization-promotion (市街化) or undivided (非線引) planning area;
  - with a 2021 price between the 10th and 90th percentile of the 2021 prices of Kumamoto plots within 10 km of the fab.

  Kumamoto plots beyond the treated distance are dropped, so spillovers and Kumamoto's own trends cannot leak into the comparison. The price window keeps the comparison to land of a similar price level: neither city centres nor remote rural land.
- **Rest of Kumamoto (original design):** Kumamoto plots beyond 10 km (beyond 30 km in the ring regressions).

**Earthquake adjustment.** The April 2016 Kumamoto earthquakes (mainshock epicentre 32.7906°N, 130.7543°E, per USGS event us20005iis; 11 km from the fab) depressed nearby prices for several years. Plots within 0–10 km and 10–20 km of the epicentre get their own indicator in the post-earthquake valuations: January 2017–2020 and July 2016–2020. That way the dip is not read as a pre-existing difference between near and far plots. One variant drops Mashiki and Nishihara, the two municipalities that recorded seismic intensity 7.

**Baselines.** β compares post-announcement growth with growth in the baseline years:

- **all:** every pre-announcement year, with the earthquake adjustment;
- **excl_quake:** pre-earthquake years plus 2021 only;
- **quake_only:** post-earthquake years only. It is reported to show that a depressed baseline *inflates* β (β is roughly the mean post-period gap minus the mean baseline gap), not to estimate the effect.

The first version of the project described its estimate as "conservative" because the baseline included the dip years. That was backwards, and `tests/test_units.py` now plants a known effect and a dip in a synthetic panel to check the direction.

**Headline range.** The README reports a range: the minimum and maximum of β over both comparison groups × the two credible baselines (all with adjustment; excl_quake).

**Distance rings.** The same model with separate `ring × post` terms for 0–5, 5–10, 10–15, 15–20 and 20–30 km, for the same four comparisons plus the original unadjusted design.

**Event studies.** The same model with `near × year` dummies, relative to 2021, and no earthquake terms: those are collinear with the year dummies. They are run against both comparison groups and for each survey alone. Two joint Wald tests of the pre-announcement coefficients are reported: one over all pre-years and one over the pre-earthquake years only. Because 2021 is the reference year, its coefficient is zero by construction.

**Inference allowing for spatial dependence** (`src/fab_inference.py`). All treated plots lie in one area, so their errors share local shocks, and site-clustered intervals are too narrow.

- **Municipality clustering** for the headline specifications. Only 9 municipalities contain treated plots, so these intervals are approximate.
- **Placebo randomization inference.** 300 placebo centres are drawn at random from the Kyushu comparison sites (never Kumamoto). For each, the same regression is run on comparison plots only, treating the comparison plots within 10 km (or 5 km) of the placebo centre as "near". The p-value is the share of placebo estimates at least as large in absolute value as the real one, counting the real one. It makes no independence assumption across nearby plots.
- **Residual Moran's I** of the primary regression, by survey and year, with the 8-nearest-neighbour weights used elsewhere.

## Model evaluation (`src/train.py`, `src/backtest.py`)

**Rows:** January-survey post-announcement valuations (2022–2026) for Kumamoto with a previous-year change. Models are trained on the January survey only.

**Features:** last year's change, distance to the fab, coordinates, last year's price, lot area, station distance, road width, floor-area ratio, land use, zoning group, planning area, flood class and landslide flag.

- **Valuation year** was removed: tree models cannot extrapolate it to future years.
- **The original `spatial_decay = 1/(distance+1)`** was dropped: it is a monotone transform of distance, so it adds nothing for a tree model.

**Candidates:**

- **Persistence:** this year's change equals last year's.
- **Damped persistence:** y = a + b · last year's change, fitted on the training rows (an AR(1) in annual changes).
- **Nearest plots' same-year change:** the mean change of the five nearest training plots in the same valuation year. In the same-year splits, the models learn from other plots' changes in the very year they predict, which persistence cannot see. This baseline gets that same information, so comparing with it shows how much of a model's edge comes from that information alone.
- **Municipality-year mean** and **training mean**.
- **Random Forest** (fixed hyperparameters), **Random Forest without location** (no distance, latitude or longitude) and **XGBoost** (randomized search with plot-grouped inner CV).

**Splits:**

| Split | What it tests |
|---|---|
| Unseen plots | 5-fold CV grouped by plot |
| Unseen areas | 8 KMeans blocks on projected coordinates, each held out once |
| Forecast | train on 2022–2024, predict 2025 and 2026, each from the previous year's change |
| Random rows | plain 5-fold CV. A plot's other years land in training, so it does not test generalisation to new plots; reference only |
| July-survey plots, same years | train on all January-survey rows, test on July-survey rows (2022–2026), excluding sites valued by both surveys |
| July-survey plots, forecast | train on January-survey rows to 2024, test on July-survey rows for 2025–2026 |

Same-year baselines (municipality-year mean, nearest plots) are skipped in the forecast splits, where the same-year values do not exist yet.

**Uncertainty.** For every split, each candidate's MAE minus persistence's MAE is reported with a 95% interval. The interval comes from 1,000 bootstrap resamples of sites, so a site's several years stay together.

**Rolling-origin backtest** (`src/backtest.py`). The forecast split has a single origin, so it is repeated from every origin year. The backtest trains on all valuations up to year t₀ and predicts t₀ + 1, within each survey: January origins 2021–2025 and July origins 2017–2025. Pre-announcement years are included, since they were all a forecaster had in 2021. The candidates are:

- persistence and damped persistence;
- a linear regression on last year's change and plot attributes (sizes and distances logged, categories one-hot);
- Random Forest, with and without location.

MAE differences from persistence get site-bootstrap intervals, per origin and pooled.

**Spatial autocorrelation.** Moran's I uses an 8-nearest-neighbour weights matrix and is computed separately for each year; pooling years would make every plot its own nearest neighbour.

**Forecast errors (`src/evaluate.py`).**

- **Permutation importance** is computed on the 2025–2026 forecasts (20 shuffles, R² scoring). Distance to the fab, latitude and longitude carry overlapping information: shuffling one alone leaves the others to stand in for it and understates location. They are therefore shuffled together as one group.
- **Location ablation:** the chosen model is refitted without them.
- **Interpretation:** permutation importance describes what the model relies on, not what drives land prices.

## Things tried that did not help

- **Wild-cluster bootstrap by municipality** (pyfixest's `wildboottest`). With 9 treated clusters it is known to be unreliable, and here it returned p = 0 for every specification after several minutes. The placebo test and municipality-clustered intervals replace it.
- **Modelling the deviation from persistence.** The model predicted this year's change minus last year's, then added last year's change back. On the forecast split it scored worse than both plain models: it learned the 2022–2024 acceleration and could not anticipate the 2026 slowdown.
- **Spatial models in an earlier version:** a Gaussian process, a mixed-effects model with municipality intercepts, and spatial lag and error models. None beat Random Forest on held-out areas, and they were removed to keep the comparison focused.
