# Land prices around TSMC's Kumamoto fab

This began as a land price prediction project focused on Japan, built around JASM, the new TSMC fab in Kikuyo, Kumamoto. It uses the two official land price surveys, 2013 to 2026:

- Chika-Kouji (地価公示), valued every January 1
- the prefectural survey (都道府県地価調査), valued every July 1

The prediction part did not beat a very simple rule: assume this year's change equals last year's. So the more useful question became how much of the price growth near the fab goes beyond what similar land elsewhere in Kyushu did.

![Mean annual price change by distance from the fab](docs/figures/distance_bands.png)

## Results

TSMC confirmed the fab in October 2021, so 2022 is the first valuation after it. "Extra growth" is relative to comparable plots, in percentage points (pp) a year.

- Within 5 km: ${ring05_primary} a year (95% CI ${ring05_primary_ci}). Depending on the comparison it ranges from +${ring05_low} to +${ring05_high} pp.
- Within ${radius} km on average: +${headline_low} to +${headline_high} pp a year. This one is weaker. I repeated the estimate at ${n_placebos} random sites elsewhere in Kyushu and ${placebo10_larger} of them gave something as large (p = ${placebo10_p}). For 5 km, none did.
- From 10 to 30 km: no premium against the Kyushu plots.
- It is fading. The gap peaked at ${es_peak} in ${es_peak_year} and was down to ${es_last} in ${last_year}.

My first version reported +3.7 pp within 10 km and called it conservative. It wasn't. The baseline included the years after the 2016 Kumamoto earthquakes, when prices near the fab were depressed, and that pushed the estimate up.

## Method

Difference-in-differences on each plot's yearly % change, with plot and survey-year fixed effects. The main comparison group is ${n_kyushu_sites} similar plots in the other six Kyushu prefectures. Plots near the 2016 epicentre get their own post-earthquake effect.

For prediction I compared Random Forest and XGBoost with the "same as last year" rule on held-out plots, held-out areas and future years. In the year-by-year backtest, no model was significantly better in any of the ${n_origins} tests.

The full specifications are in [docs/methods.md](docs/methods.md), and [notebooks/findings.ipynb](notebooks/findings.ipynb) goes through the results with charts.

## Limitations

- These are appraisals, not sale prices, so they move more smoothly than the market.
- Only ${n_sites_05} sites are within 5 km of the fab.
- Trends before the announcement were not perfectly parallel, so I read this as an association, not proof of cause.
- A second fab, a new airport terminal, road projects and earthquake rebuilding happened nearby in the same period. I can't separate them.

## Running it

```bash
pip install -r requirements.txt
python scripts/download_data.py    # MLIT files, about 140 datasets
python main.py --all
streamlit run dashboard.py
pytest
```

The numbers above are filled in from the pipeline output by `scripts/render_docs.py`, so edit `docs/README.template.md` and not this file.

Data: MLIT National Land Numerical Information (Japan Public Data License 1.0).
