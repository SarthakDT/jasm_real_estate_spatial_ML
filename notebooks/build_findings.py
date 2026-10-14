"""
Build and execute notebooks/findings.ipynb, the stakeholder summary.

Run after the pipeline (`python main.py --all`):
    python notebooks/build_findings.py

The notebook is committed with its outputs so it renders on GitHub. Every
number in the prose is computed from the pipeline outputs when this file
runs, through src/report.py (shared with the README) and `facts()` below, so
a rebuild after new data updates the text as well as the charts.
"""

import os
import sys

import nbformat as nbf
import pandas as pd
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "findings.ipynb")
sys.path.insert(0, ROOT)

from src import config, fab_impact, report  # noqa: E402


def kumamoto_cumulative() -> pd.DataFrame:
    """2021-to-latest change for Kumamoto plots, each site counted once. The notebook's setup cell does the same."""
    cum = pd.read_csv(fab_impact.CUMULATIVE_PATH, encoding="utf-8-sig")
    common = pd.read_csv(config.COMMON_SITES_PATH, encoding="utf-8-sig")
    cum = cum[~cum["plot_id"].isin(common["l02_plot_id"])]
    return cum[cum["pref_code"] == int(config.KUMAMOTO)]


def facts() -> dict:
    """Numbers quoted only in the notebook's prose."""
    cum = kumamoto_cumulative()
    towns = (cum.groupby("municipality").agg(plots=("cum_change", "size"), change=("cum_change", "median"))
             .query("plots >= 3").sort_values("change", ascending=False))
    top = towns.head(3)
    res5 = cum[(cum["land_use"] == "residential") & (cum["distance_to_jasm_km"] <= 5)]
    stage2 = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in (config.STAGE2_PATH, config.STAGE2_L02_PATH)])
    latest = stage2.sort_values("valuation_year").groupby("site_id").last()
    near5 = latest[latest["distance_to_jasm_km"] <= 5]
    short = {"Kikuyo-cho": "Kikuyo", "Ozu-machi": "Ozu", "Koshi-shi": "Koshi"}
    groups = pd.read_csv(fab_impact.COMPARISON_GROUPS_PATH, encoding="utf-8-sig")
    post = groups[groups["year"] >= config.FIRST_POST_VALUATION_YEAR + 1]   # from the second post-announcement year
    near5_growth = post.loc[post["group"] == "Within 5 km of the fab", "mean_pct_change"]
    kyushu = post.loc[post["group"] == "Kyushu comparison plots", "mean_pct_change"]
    return {
        "near5_range": f"{near5_growth.min():.0f}–{near5_growth.max():.0f}%",
        "kyushu_range": f"{kyushu.min():.0f}–{kyushu.max():.0f}%",
        "top_towns": ", ".join(f"{short.get(m, m)} ({report.pct(c, 0)})" for m, c in top["change"].items()),
        "n_towns": len(towns),
        "n_towns_falling": int((towns["change"] < 0).sum()),
        "res5_first": f"¥{res5['price_first'].median():,.0f}",
        "res5_last": f"¥{res5['price_last'].median():,.0f}",
        "res5_change": report.pct(res5["cum_change"].median(), 0),
        "prefecture_change": report.pct(cum["cum_change"].median(), 0),
        "flood5": f"{int((near5['flood_risk_class'] > 0).sum())} of {len(near5)}",
    }


v = report.values()
f = facts()
cells = []


# Fixed cell ids and no timing metadata, so a rebuild only changes the file
# when its content changes.
def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip(), id=f"cell-{len(cells):02d}"))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip(), id=f"cell-{len(cells):02d}"))


md(f"""
# The TSMC fab and Kumamoto land prices: what we found

**For:** planners, landowners, developers and investors following the semiconductor build-out around Kikuyo, Kumamoto.
**Data:** MLIT's two official land-price surveys: Chika-Kouji (地価公示, valued every January 1) and the prefectural survey (都道府県地価調査, valued every July 1), 2013–2026, for Kumamoto and, as a comparison, the other six Kyushu prefectures.
**Event:** TSMC confirmed its Kumamoto fab (JASM) in October 2021, so the 2022 valuation is the first after it in both surveys.

## Summary

1. **Land close to the fab has appreciated much faster since the announcement, and the premium is local.**
   - **Within 5 km:** price growth has run about **{v['ring05_low']}–{v['ring05_high']} percentage points a year** above comparable land, depending on the comparison.
   - **Between 5 and 10 km:** about {v['ring510_low']}–{v['ring510_high']} points.
   - **Beyond 10 km:** no premium.
2. **Averaged over 10 km, the figure is +{v['headline_low']} to +{v['headline_high']} points a year.** The range spans two comparison groups (similar land elsewhere in Kyushu, and the rest of Kumamoto) and two ways of handling the 2016 earthquakes.
3. **How sure can we be?**
   - **Within 5 km:** the premium stands out clearly. It is larger than the same estimate around each of {v['n_placebos']} randomly chosen places elsewhere in Kyushu.
   - **The 10 km average:** less clear-cut. About 1 in {round(int(v['n_placebos']) / max(int(v['placebo10_larger']), 1))} random places shows a gap as large.
4. **In money terms,** typical residential land within 5 km went from about {f['res5_first']} to {f['res5_last']} per m² between the 2021 and latest valuations (**{f['res5_change']}**). The Kumamoto-wide median was {f['prefecture_change']}.
5. **The towns that gained most** were {f['top_towns']}. In {f['n_towns_falling']} of the {f['n_towns']} municipalities with enough benchmark sites to judge, the median price fell.
6. **The boom is cooling.**
   - **Peak:** growth within 5 km peaked at {v['near5_peak']} a year ({v['near5_peak_when']}).
   - **Latest:** {v['near5_last_l02']} in July {v['near5_last_l02_year']}.
   - **The gap to the comparison:** down from {v['es_peak']} a year at its peak to {v['es_last']} in {v['last_year']}.
7. **The growth zone is mostly outside mapped flood areas,** which cover {f['flood5']} sites within 5 km.
8. **What this project cannot do is forecast.** No model predicted next year's changes better than the rule "same as last year", in any test, including a backtest from {v['n_origins']} starting years. Its value is *measuring* what happened around the fab and *monitoring* it twice a year, not predicting prices.

**What "the fab" means here.** The estimates cover everything that changed near the fab at the same time:

- suppliers and new housing demand;
- the second fab announced in February 2024;
- the new airport terminal (March 2023);
- road projects;
- reconstruction after the 2016 earthquakes.

They show how much faster land near the fab appreciated than comparable land, not how much the fab alone caused.

The last section sets out the work that would extend this further.
""")

md("""
<details><summary>How to re-run this notebook</summary>

From the repository root run `python scripts/download_data.py`, `python main.py --all`, then `python notebooks/build_findings.py`. This notebook only reads the pipeline's outputs in `data/` and `docs/figures/`.
</details>
""")

code("""
import json
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
from IPython.display import Image, display
from matplotlib.patches import Patch
from src import config, fab_impact, fab_inference, plot_style
%matplotlib inline

bands = pd.read_csv(fab_impact.DISTANCE_BANDS_PATH, encoding="utf-8-sig")
groups = pd.read_csv(fab_impact.COMPARISON_GROUPS_PATH, encoding="utf-8-sig")
did = json.load(open(fab_impact.DID_RESULTS_PATH, encoding="utf-8"))
comparison = pd.read_csv(config.MODEL_COMPARISON_PATH)
backtest = pd.read_csv(config.BACKTEST_PATH)
common = pd.read_csv(config.COMMON_SITES_PATH, encoding="utf-8-sig")
# Kumamoto plots only, and about 25 sites are valued by both surveys: count each once.
cum = pd.read_csv(fab_impact.CUMULATIVE_PATH, encoding="utf-8-sig")
cum = cum[~cum["plot_id"].isin(common["l02_plot_id"]) & (cum["pref_code"] == int(config.KUMAMOTO))]
stage2 = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in (config.STAGE2_PATH, config.STAGE2_L02_PATH)])
RING_LABELS = ["0–5 km", "5–10 km", "10–20 km", "20–40 km", "40+ km"]
""")

md(f"""
## 1. Land near the fab took off after the announcement, in both surveys

Each line is the average yearly price change of benchmark plots at a given distance from the fab. The left panel is the January survey, the right the July survey. The dashed line is similar land elsewhere in Kyushu: residential and commercial plots in towns, at the same price level as land near the fab.

Before 2022 the bands moved within a few points of each other. From 2022 the plots within 5 km pulled away, rising {f['near5_range']} a year from 2023 on. Comparable land elsewhere in Kyushu rose {f['kyushu_range']} a year.
""")
code("""display(Image(filename=fab_impact.BANDS_FIGURE))""")

md("""
**Like for like.** Near-fab plots next to urban residential land in Kumamoto (mostly Kumamoto City) and the Kyushu comparison plots: mean annual change.
""")
code("""
recent = groups[groups["year"] >= 2021].pivot_table(index=["survey", "group"], columns="year", values="mean_pct_change")
order = list(dict.fromkeys(groups["group"]))
recent = recent.reindex([(s, g) for s in ("L01", "L02") for g in order])
recent.index = [f"{g} ({'Jan' if s == 'L01' else 'Jul'})" for s, g in recent.index]
recent.rename_axis("Mean annual change").style.set_uuid("table0").format("{:+.1f}%")
""")

md(f"""
## 2. How big is the premium, and how far does it reach?

Prices were rising in many places, so a chart alone cannot show how much faster land near the fab grew. The estimate below compares each plot with **its own growth before the announcement** and with **the same survey's market in the same year**. The comparison group is similar land elsewhere in Kyushu ({v['n_kyushu_sites']} sites, defined before looking at results). The 2016 earthquake years are adjusted for.

The bars show the extra growth per year since 2022, with 95% ranges.
""")
code("""
rings = pd.DataFrame(did["rings"]["primary"]["rings"])
fig, ax = plot_style.figure(8, 4)
significant = rings["p_value"] < 0.05
colors = [plot_style.SERIES if s and e > 0 else "#b4b2ab" for s, e in zip(significant, rings["estimate_pp"])]
ax.bar(rings["ring"], rings["estimate_pp"], color=colors, width=0.6,
       yerr=[rings["estimate_pp"] - rings["ci_low"], rings["ci_high"] - rings["estimate_pp"]],
       error_kw={"ecolor": plot_style.TEXT_SECONDARY, "elinewidth": 1, "capsize": 3})
ax.axhline(0, color=plot_style.TEXT_SECONDARY, linewidth=0.8)
for x, (est, high, n) in enumerate(zip(rings["estimate_pp"], rings["ci_high"], rings["n_sites"])):
    ax.text(x, max(high, 0) + 0.3, f"{est:+.1f} pp", ha="center", va="bottom", fontsize=9, color=plot_style.TEXT)
    ax.text(x, rings["ci_low"].min() - 1.0, f"{n} sites", ha="center", fontsize=8, color=plot_style.TEXT_SECONDARY)
ax.set_ylim(rings["ci_low"].min() - 1.4, rings["ci_high"].max() + 1.8)
ax.set_ylabel("Extra price growth per year (pp)")
ax.set_xlabel("Distance from the fab")
plot_style.title(ax, "The premium is concentrated within 5 km of the fab",
                 "Extra annual land-price growth since 2022 against similar land elsewhere in Kyushu, both surveys")
""")

md(f"""
**The answer depends somewhat on the comparison.** Against the rest of Kumamoto instead of Kyushu, and with the earthquake years handled in two different ways, the average within 10 km ranges from +{v['headline_low']} to +{v['headline_high']} points a year. The first version of this project reported only the top of that range, +3.7.
""")
code("""
keys = did["headline_range"]["specs"] + ["kyushu_5km", "kyushu_l01", "kyushu_l02", "kyushu_no_jul2021"]
table = pd.DataFrame([did["summary"][k] for k in keys])[["label", "estimate_pp", "ci_low", "ci_high", "n_near_sites"]]
(table.set_index("label").rename_axis("Within 10 km unless stated")
      .style.set_uuid("table1").format({"estimate_pp": "{:+.1f} pp", "ci_low": "{:+.1f}", "ci_high": "{:+.1f}", "n_near_sites": "{:d}"})
      .relabel_index(["Extra growth per year", "95% range from", "to", "Sites near the fab"], axis=1))
""")

md(f"""
**Could it be chance?** Land prices move together locally, so a cluster of fast-growing plots can appear anywhere. The same estimate was therefore repeated around {v['n_placebos']} randomly chosen places elsewhere in Kyushu:

- **Within 5 km:** none of the random places comes close to the fab's estimate.
- **Within 10 km:** {v['placebo10_larger']} of {v['n_placebos']} random places show a gap at least as large. The 10 km average alone would not be convincing; the 5 km figure is.
""")
code("""display(Image(filename=fab_inference.PLACEBO_FIGURE))""")

md(f"""
**Were near and far plots already moving apart before the announcement?** The chart compares plots within 10 km with each comparison group, year by year, relative to 2021. 2021 is the reference year, so it is zero by design.

- **Against similar land elsewhere in Kyushu:** near plots grew about 1 point a year faster in 2014–2015, while much of Kyushu was still falling. They then moved in step until 2021.
- **Against the rest of Kumamoto:** near plots moved in step before the 2016 earthquakes. They then ran about 1 point a year behind for five years: the epicentre was next to the fab towns.
- **After the announcement:** the gap reached {v['es_peak']} a year in {v['es_peak_year']}. That is several times larger than anything before, but neither comparison is perfect, which is why the results are given as a range.
""")
code("""display(Image(filename=fab_impact.EVENT_STUDY_FIGURE))""")

md("""
## 3. Who gained, and by how much

Median price change from the 2021 valuation (the last before the announcement) to the latest, for each Kumamoto municipality with at least three benchmark sites. Bars in blue are towns whose sites are mostly within 10 km of the fab.
""")
code("""
towns = (cum.groupby("municipality")
         .agg(plots=("cum_change", "size"), change=("cum_change", "median"), km=("distance_to_jasm_km", "median"))
         .query("plots >= 3").sort_values("change"))
prefecture = cum["cum_change"].median()
shown = pd.concat([towns.tail(12), towns.head(4)]).drop_duplicates().sort_values("change")

fig, ax = plot_style.figure(8, 6)
colors = [plot_style.SERIES if km <= 10 else "#b4b2ab" for km in shown["km"]]
ax.barh([f"{m}  ({km:.0f} km)" for m, km in zip(shown.index, shown["km"])], shown["change"], color=colors, height=0.65)
ax.axvline(prefecture, color=plot_style.TEXT_SECONDARY, linestyle="--", linewidth=1)
ax.text(prefecture + 0.8, -0.9, f"Kumamoto median {prefecture:+.0f}%", fontsize=8, color=plot_style.TEXT_SECONDARY)
for y, val in enumerate(shown["change"]):
    ax.text(val + (0.8 if val >= 0 else -0.8), y, f"{val:+.0f}%", va="center", ha="left" if val >= 0 else "right", fontsize=8)
ax.axvline(0, color=plot_style.TEXT_SECONDARY, linewidth=0.8)
ax.set_xlim(shown["change"].min() - 6, shown["change"].max() + 6)
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=plot_style.SERIES, label="Median site within 10 km of the fab"),
                   Patch(color="#b4b2ab", label="Median site farther away")],
          frameon=False, fontsize=8, loc="lower right")
ax.set_xlabel("Median price change 2021 to latest valuation (%)")
plot_style.title(ax, "The fab towns gained far more than the rest of Kumamoto",
                 f"Top 12 and bottom 4 of {len(towns)} municipalities; both surveys, each site counted once")
""")

md("""
**In yen.** Residential sites only, so that shops and offices in city centres do not skew the comparison. "Change for a 250 m² lot" scales the typical change per m² to a plot of roughly median size.
""")
code("""
res = cum[cum["land_use"] == "residential"].copy()
res["ring"] = pd.cut(res["distance_to_jasm_km"], [0, 5, 10, 20, 40, 200], labels=RING_LABELS)
res["yen_change"] = res["price_last"] - res["price_first"]
yen = res.groupby("ring", observed=True).agg(
    plots=("cum_change", "size"),
    price_2021=("price_first", "median"),
    price_latest=("price_last", "median"),
    change_pct=("cum_change", "median"),
    yen_per_m2=("yen_change", "median"),
)
yen["lot_250"] = yen["yen_per_m2"] * 250
(yen.rename_axis("Distance from fab")
    .style.set_uuid("table2").format({"price_2021": "¥{:,.0f}", "price_latest": "¥{:,.0f}", "change_pct": "{:+.0f}%",
                   "yen_per_m2": lambda x: f"{'+' if x >= 0 else '−'}¥{abs(x):,.0f}",
                   "lot_250": lambda x: f"{'+' if x >= 0 else '−'}¥{abs(x) / 1e6:.1f}M"})
    .relabel_index(["Sites", "Median ¥/m² 2021", "Median ¥/m² latest", "Median change",
                    "Median change ¥/m²", "Change for a 250 m² lot"], axis=1))
""")

md(f"""
Across all land uses, the median site within 10 km gained {v['cum_near']} from 2021 to the latest valuation, against {v['cum_rest']} for the rest of Kumamoto. Like-for-like comparisons are less stark:

- **Urban residential land 10–30 km away,** mostly in Kumamoto City: {v['cum_urban']}.
- **Similar land elsewhere in Kyushu:** {v['cum_kyushu']}.

Section 2 shows no extra growth beyond 10 km, so Kumamoto City's rise mostly reflects its own trend rather than a spillover from the fab.
""")
code("""display(Image(filename=fab_impact.MAP_FIGURE))""")

md(f"""
## 4. Latest reading: the boom is cooling

The July {v['last_year']} prefectural survey is the newest official data, six months after the January survey. Growth within 5 km of the fab has now slowed for two readings in a row, in both surveys. In the July {v['last_year']} survey, the gap between near plots and the Kyushu comparison ({v['es_last_l02']} a year, range {v['es_last_l02_ci']}) is no longer statistically distinguishable from zero.
""")
code("""
recent = bands[bands["year"] >= 2023].pivot_table(index="band", columns=["survey", "year"], values="mean_pct_change")
recent = recent.reindex(RING_LABELS)
recent.columns = [f"{'Jan' if s == 'L01' else 'Jul'} {y}" for s, y in recent.columns]
recent = recent[sorted(recent.columns, key=lambda c: (int(c[-4:]), c.startswith("Jul")))]
recent.rename_axis("Distance from fab").style.set_uuid("table3").format("{:+.1f}%")
""")
md("""
Whether this is a plateau, a pause before the second fab, or the start of a correction cannot be read from appraisals alone (see the plan in section 8).
""")

md("""
## 5. Flood exposure in the growth zone

Planners will want to know whether the fastest-appreciating land, and the development it attracts, sits in flood-prone areas. Using MLIT's flood-inundation zones, the sites near the fab are mostly on higher ground; flood exposure is concentrated in Kumamoto City.
""")
code("""
latest = stage2.sort_values("valuation_year").groupby("site_id").last()
latest["ring"] = pd.cut(latest["distance_to_jasm_km"], [0, 5, 10, 20, 40, 200], labels=RING_LABELS)
flood = latest.groupby("ring", observed=True).agg(sites=("flood_risk_class", "size"),
                                                  in_flood_zone=("flood_risk_class", lambda s: (s > 0).sum()))
flood["share"] = flood["in_flood_zone"] / flood["sites"]
(flood.rename_axis("Distance from fab")
      .style.set_uuid("table4").format({"share": "{:.0%}"})
      .relabel_index(["Sites", "In a mapped flood zone", "Share"], axis=1))
""")
md("""
Caveat: the flood layer is MLIT's FY2012 edition, and benchmark sites are a sample of locations, not every new development site. Updating the layer is a quick item in the plan.
""")

md(f"""
## 6. What the forecasting models can and cannot do

The project also trained machine-learning models (Random Forest and XGBoost) on the January survey to predict each plot's price change, and tested them on the July survey's plots, which they never saw.

- **Forecasting the next year:** no model beat the rule "this year's change will equal last year's", in either survey. A backtest from {v['n_origins']} starting years (2017–2025) found the same every time. In none of {v['n_origin_comparisons']} model-year comparisons was a model significantly better than the rule.
- **Filling gaps between plots** (same years, unseen plots): the models make fewer large misses than the rule, but their *typical* miss is no smaller.
""")
code("""
pick = {"forecast": "Forecast 2025–26, January survey", "external_l02_forecast": "Forecast 2025–26, July survey",
        "unseen_plots": "Unseen plots, January survey", "external_l02": "Unseen plots, July survey"}
rows = ["Persistence (last year's change)", "Random Forest", "XGBoost"]
sub = comparison[comparison["split"].isin(pick)].assign(test=lambda d: d["split"].map(pick))
mae = sub.pivot(index="model", columns="test", values="mae").loc[rows, list(pick.values())]
mae.index = ["Rule: same as last year", "Random Forest", "XGBoost"]
mae.rename_axis("Average miss (pp)").style.set_uuid("table5").format("{:.2f}").highlight_min(axis=0, props="font-weight: bold")
""")
md("""
**Practical meaning:** do not use this project's models to forecast next year's land prices. Last year's change is as good a guide as anything here, and it misses turning points. Better forecasts need leading indicators such as transaction volumes, building permits and population inflows, not a more complex model on the same data.
""")

md(f"""
## 7. What this means for decisions

**Prefecture and municipal planners**
- Price pressure associated with the fab is concentrated within about 5 km (Kikuyo, Ozu and parts of Koshi) and is gone by 10 km. Housing-affordability and infrastructure measures aimed at it can be targeted there rather than prefecture-wide.
- Kumamoto City's rise is mostly its own trend, not a fab spillover.
- Outside the Kumamoto–fab corridor, median prices are falling in many municipalities. The fab has not changed that.
- The appreciation zone is largely outside mapped flood areas, which is reassuring for development that follows it. This should be re-checked with current flood maps.

**Landowners and developers**
- The premium is very local. Being 5 km or 15 km from the fab makes a large difference.
- Growth near the fab has slowed for two readings in a row. Past momentum is not a reliable guide to the next few years.

**Investors**
- The analysis measures what has happened; it does not provide a price forecast, and nothing here is investment advice. The evidence fits a one-off repricing of land near the fab that is now fading, rather than a steady trend.

## How much to trust these numbers

- **Data accuracy.** Every price change computed here matches MLIT's own published change rate wherever MLIT publishes one, in all seven Kyushu prefectures.
- **Two surveys, not fully independent.**
  - The January and July surveys use mostly different plots, and both show the premium.
  - About 25 sites are valued by both and are counted once.
  - July appraisers know the January prices.
- **Benchmark prices are expert appraisals, not sale prices.** Appraisals react to the market with a lag and smooth it, so real transaction prices near the fab may have moved more, and earlier.
- **Few sites very close to the fab:** {v['n_sites_05']} within 5 km across both surveys, so the 5 km figures have wide ranges.
- **Not a controlled experiment.** Near and far land were not moving perfectly in step before the announcement. The figures show how much faster land near the fab appreciated than comparable land, and the fab arrived together with other investment.
""")

md("""
## 8. Making the project more valuable: plan

**Where the value is today:** a validated, reproducible measurement of how much faster land near the fab has appreciated, and how far that reaches. It is measured against comparable land elsewhere in Kyushu, in two official surveys, and refreshed twice a year.

**Where it falls short:**

- appraisal values that lag the market;
- no view of who is affected (renters, households);
- no way to separate the fab from what came with it;
- no forecasting value.

| # | Work | What it adds for stakeholders | Status / effort | Needs |
|---|---|---|---|---|
| 1 | **Add the prefectural land price survey** (都道府県地価調査) and a Kyushu-wide comparison group | About twice as many plots near the fab, a July reading six months after each January one, and comparable land outside Kumamoto | **Done** | — |
| 2 | **Twice-yearly refresh and monitor** | One command after each March (January survey) and September (July survey) release updates every figure, the README and the dashboard | 1 day | Nothing new |
| 3 | **Update the flood layer** to MLIT's current flood-inundation maps, and add landslide and liquefaction exposure for the growth zone | A current hazard check on where the fab is pulling development | 0.5–1 day | Nothing new |
| 4 | **Add actual transaction prices** (MLIT Real Estate Information Library API) | Real sale prices and deal volumes, quarterly. Shows whether the market is running ahead of appraisals and gives an earlier read on the slowdown | 2–3 days | Free API key |
| 5 | **Add housing and population data** (e-Stat: rents, household inflows by municipality) | An affordability and displacement view: who is being priced out, and where | 3–5 days | Free app ID |
| 6 | **Separate the first fab from the second** (announced in February 2024) | Whether the 2024–2026 valuations already price in the second fab, and what remains to come | Needs item 4 first | — |

**Recommended next step:** items 2 and 3. They need no new accounts, take about two days together, and turn the current analysis into a monitor that updates with each MLIT release.

**What not to invest in:** more complex price-forecasting models on appraisal data alone. Section 6 shows, on two surveys and many starting years, that the data does not support it. Forecasting becomes worthwhile only after transaction and population data (items 4–5) supply leading indicators.
""")


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NotebookClient(nb, timeout=600, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": HERE}}).execute()
    for cell in nb.cells:
        # Import-time warnings on stderr would commit local paths.
        cell["outputs"] = [o for o in cell.get("outputs", []) if o.get("name") != "stderr"]
        # Styled tables also carry a text fallback containing a memory address.
        for output in cell["outputs"]:
            if "text/html" in output.get("data", {}):
                output["data"].pop("text/plain", None)
    nbf.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
