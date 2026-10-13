"""
Stage 5 — Is land near the JASM fab appreciating faster since the announcement?

TSMC confirmed its Kumamoto fab in October 2021. Two official surveys value
benchmark plots each year: Chika-Kouji (L01, January 1) and the prefectural
survey (L02, July 1). In both, the 2022 valuation is the first after the
announcement.

The analysis compares the annual % price change of Kumamoto plots near the
fab with a comparison group, before and after 2022, with plot fixed effects
(each plot against its own trend) and survey-by-year fixed effects (each
valuation against its survey's market that year). The specifications below
were fixed before the results were seen; docs/methods.md records them.

Comparison groups
  kyushu    (primary) periurban plots in the other six Kyushu prefectures:
            residential or commercial land in an urbanization-promotion or
            undivided planning area, with a 2021 price inside the 10th-90th
            percentile of Kumamoto plots within 10 km of the fab. Kumamoto
            plots beyond the treated distance are left out, so spillovers and
            Kumamoto's own trends cannot leak into the comparison.
  kumamoto  Kumamoto plots farther from the fab (the original design).

Earthquake adjustment
  The April 2016 Kumamoto earthquakes (mainshock epicentre 11 km from the
  fab) depressed nearby prices for several years. Plots within 0-10 and
  10-20 km of the epicentre get their own effect in the post-earthquake
  valuations (L01 2017-2020, L02 2016-2020), so the dip is not mistaken for
  a pre-existing near-fab gap. No Kyushu comparison plot is within 20 km of
  the epicentre, so against that group the adjustment amounts to comparing
  near-fab plots' post-announcement years with their pre-earthquake years
  and 2021. Event studies are not adjusted: they show the dip.

Baselines (the pre-announcement years each plot is compared with)
  all          every pre-announcement year, with the earthquake adjustment
  excl_quake   pre-earthquake years and 2021 only
  quake_only   post-earthquake years only (shows how the dip inflates estimates)
"""

import json
import os

import numpy as np
import pandas as pd
import pyfixest as pf
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from scipy import stats

from src import config, geo_utils, plot_style
from src.data_sources.hazards import load_admin_boundaries
from src.logging_utils import get_logger

log = get_logger(__name__)


HISTORY_RELEASE_YEAR = 2021      # last release before the announcement
REFERENCE_YEAR = 2021            # event-study coefficients are relative to this year
TREATMENT_RADIUS_KM = 10
RINGS_KM = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30)]
BANDS = [(0, 5, "0–5 km"), (5, 10, "5–10 km"), (10, 20, "10–20 km"), (20, 40, "20–40 km"), (40, np.inf, "40+ km")]
SURVEY_LABELS = {"L01": "January survey (Chika-Kouji)", "L02": "July survey (prefectural)"}

# 2016 Kumamoto earthquake mainshock (Mw 7.0, 16 April 2016 01:25 JST),
# USGS event us20005iis.
EPICENTRE = (32.7906, 130.7543)
QUAKE_RINGS_KM = [(0, 10), (10, 20)]
# Post-earthquake, pre-announcement valuations per survey (the July survey's
# 2016 valuation already followed the April earthquakes).
QUAKE_PERIOD = {"L01": range(2017, 2021), "L02": range(2016, 2021)}
EARTHQUAKE_FIRST_VALUATION = {s: r.start for s, r in QUAKE_PERIOD.items()}
# Municipalities where JMA recorded seismic intensity 7: Mashiki and Nishihara.
INTENSITY_7_MUNIS = ("43443", "43432")
# TSMC announced the second Kumamoto fab in February 2024: first valuations
# after it are July 2024 (L02) and January 2025 (L01).
PHASE2_FIRST_VALUATION = {"L01": 2025, "L02": 2024}

# Pre-specified comparison group (see the module docstring).
CONTROL_LAND_USES = ("residential", "commercial")
CONTROL_PLANNING_AREAS = ("urbanization", "undivided")
CONTROL_PRICE_PERCENTILES = (10, 90)

DISTANCE_BANDS_PATH = os.path.join(config.ANALYSIS_DIR, "distance_bands.csv")
COMPARISON_GROUPS_PATH = os.path.join(config.ANALYSIS_DIR, "comparison_groups.csv")
DID_RESULTS_PATH = os.path.join(config.ANALYSIS_DIR, "did_results.json")
PANEL_PATH = os.path.join(config.ANALYSIS_DIR, "price_change_panel.csv")
CUMULATIVE_PATH = os.path.join(config.ANALYSIS_DIR, "cumulative_change.csv")
BANDS_FIGURE = os.path.join(config.FIGURES_DIR, "distance_bands.png")
EVENT_STUDY_FIGURE = os.path.join(config.FIGURES_DIR, "event_study.png")
MAP_FIGURE = os.path.join(config.FIGURES_DIR, "fab_map.png")


# ── Data ──────────────────────────────────────────────────────────────────────
def load_prices() -> pd.DataFrame:
    """The stage-1 price table: every plot-year price, both surveys, all loaded prefectures."""
    if not os.path.isfile(config.PLOT_PRICES_PATH):
        raise FileNotFoundError(f"{config.PLOT_PRICES_PATH} missing. Run stage 1 first.")
    return pd.read_parquet(config.PLOT_PRICES_PATH)


def build_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per plot and year with the annual % price change, distances and group flags."""
    p = prices[["survey", "pref_code", "plot_id", "site_id", "year", "price"]]
    prev = p[["plot_id", "year", "price"]].assign(year=p["year"] + 1).rename(columns={"price": "prev_price"})
    panel = p.merge(prev, on=["plot_id", "year"])
    panel["pct_change"] = (panel["price"] - panel["prev_price"]) / panel["prev_price"] * 100.0

    # Location and attributes from each plot's latest record.
    latest = (prices.sort_values("year").groupby("plot_id")
              [["latitude", "longitude", "muni_code", "land_use", "planning_area"]].last())
    panel = panel.join(latest, on="plot_id")
    panel["municipality"] = panel["muni_code"].map(config.MUNI_NAMES).fillna(panel["muni_code"])
    panel["distance_to_jasm_km"] = geo_utils.distance_to_jasm_km(panel)
    panel["distance_to_epicentre_km"] = geo_utils.distance_km(panel, EPICENTRE)
    panel["band"] = pd.cut(panel["distance_to_jasm_km"], [b[0] for b in BANDS] + [np.inf],
                           labels=[b[2] for b in BANDS], right=False)
    panel["post"] = panel["year"] >= config.FIRST_POST_VALUATION_YEAR
    panel["survey_year"] = panel["survey"] + "_" + panel["year"].astype(str)
    panel["quake_period"] = [y in QUAKE_PERIOD[s] for s, y in zip(panel["survey"], panel["year"])]
    panel["kumamoto"] = panel["pref_code"] == config.KUMAMOTO

    # Comparison-group eligibility, fixed by the 2021 price level of the
    # plots near the fab.
    price_2021 = prices[prices["year"] == HISTORY_RELEASE_YEAR].set_index("plot_id")["price"]
    panel["price_2021"] = panel["plot_id"].map(price_2021)
    near_2021 = panel.loc[panel["kumamoto"] & (panel["distance_to_jasm_km"] <= TREATMENT_RADIUS_KM)]
    lo, hi = np.percentile(near_2021.drop_duplicates("plot_id")["price_2021"].dropna(), CONTROL_PRICE_PERCENTILES)
    panel["control_eligible"] = (
        ~panel["kumamoto"]
        & panel["land_use"].isin(CONTROL_LAND_USES)
        & panel["planning_area"].isin(CONTROL_PLANNING_AREAS)
        & panel["price_2021"].between(lo, hi)
    )
    panel.attrs["control_price_range"] = (float(lo), float(hi))
    return panel.sort_values(["survey", "plot_id", "year"]).reset_index(drop=True)


def distance_band_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Kumamoto plots: mean annual change by distance band, survey and year."""
    return (
        panel[panel["kumamoto"]].groupby(["survey", "band", "year"], observed=True)
        .agg(mean_pct_change=("pct_change", "mean"), median_pct_change=("pct_change", "median"),
             n_plots=("plot_id", "nunique"))
        .reset_index()
    )


def comparison_group_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Like-for-like descriptive contrasts: near-fab plots against comparable land elsewhere."""
    kum = panel["kumamoto"]
    groups = {
        "Within 5 km of the fab": kum & (panel["distance_to_jasm_km"] <= 5),
        "5–10 km": kum & panel["distance_to_jasm_km"].between(5, 10, inclusive="right"),
        "Kumamoto urban residential, 10–30 km": kum & panel["distance_to_jasm_km"].between(10, 30, inclusive="right")
            & (panel["land_use"] == "residential") & (panel["planning_area"] == "urbanization"),
        "Kyushu comparison plots": panel["control_eligible"],
        "Kumamoto, 40+ km": kum & (panel["distance_to_jasm_km"] > 40),
    }
    rows = []
    for name, mask in groups.items():
        g = (panel[mask].groupby(["survey", "year"])
             .agg(mean_pct_change=("pct_change", "mean"), median_pct_change=("pct_change", "median"),
                  n_plots=("plot_id", "nunique")).reset_index())
        rows.append(g.assign(group=name))
    return pd.concat(rows, ignore_index=True)


# ── Regressions ───────────────────────────────────────────────────────────────
# Standard errors count every fixed-effect level as a parameter (the more
# conservative choice; it matches the earlier dummy-variable estimates to 0.1%).
SSC = pf.ssc(adj=True, fixef_k="full", cluster_adj=True)


def _fit(terms: list[str], data: pd.DataFrame, vcov: dict | str | None = None):
    """
    OLS of the annual % change on `terms` with plot and survey-by-year fixed
    effects absorbed (pyfixest), errors clustered by site unless `vcov` says
    otherwise.
    """
    return pf.feols(f"pct_change ~ {' + '.join(terms)} | plot_id + survey_year", data=data,
                    vcov=vcov or {"CRV1": "site_id"}, ssc=SSC)


def _coef(fit, name: str) -> dict:
    ci = fit.confint()
    return {"estimate_pp": float(fit.coef()[name]), "ci_low": float(ci.loc[name].iloc[0]),
            "ci_high": float(ci.loc[name].iloc[1]), "p_value": float(fit.pvalue()[name])}


def sample(panel: pd.DataFrame, control: str = "kyushu", treated_within_km: float = TREATMENT_RADIUS_KM,
           baseline: str = "all", survey: str | None = None, exclude_munis: tuple = (),
           exclude_kumamoto_city: bool = False, exclude: tuple = ()) -> pd.DataFrame:
    """Rows for one specification: Kumamoto plots near the fab plus the chosen comparison group."""
    if control == "kyushu":
        d = panel[(panel["kumamoto"] & (panel["distance_to_jasm_km"] <= treated_within_km))
                  | panel["control_eligible"]]
    elif control == "kumamoto":
        d = panel[panel["kumamoto"]]
    else:
        raise ValueError(f"Unknown comparison group {control!r}")
    if survey:
        d = d[d["survey"] == survey]
    if baseline == "excl_quake":
        d = d[~d["quake_period"]]
    elif baseline == "quake_only":
        d = d[d["post"] | d["quake_period"]]
    elif baseline != "all":
        raise ValueError(f"Unknown baseline {baseline!r}")
    if exclude_munis:
        d = d[~d["muni_code"].isin(exclude_munis)]
    if exclude_kumamoto_city:
        d = d[~d["municipality"].str.startswith("Kumamoto-shi")]
    for s, y in exclude:  # (survey, year) valuations to leave out
        d = d[~((d["survey"] == s) & (d["year"] == y))]
    return d.copy()


def _quake_terms(d: pd.DataFrame) -> list[str]:
    """Epicentre-ring x post-earthquake-valuation indicators that vary in this sample."""
    terms = []
    for lo, hi in QUAKE_RINGS_KM:
        name = f"quake_{lo}_{hi}"
        d[name] = (d["distance_to_epicentre_km"].between(lo, hi, inclusive="left") & d["quake_period"]).astype(int)
        if d[name].nunique() > 1:
            terms.append(name)
    return terms


def did_estimate(panel: pd.DataFrame, radius_km: float = TREATMENT_RADIUS_KM, control: str = "kyushu",
                 quake_control: bool = True, baseline: str = "all", label: str = "", **filters) -> dict:
    """Average extra annual % change for Kumamoto plots within radius_km after the announcement."""
    d = sample(panel, control, radius_km, baseline, **filters)
    d["near"] = d["kumamoto"] & (d["distance_to_jasm_km"] <= radius_km)
    d["near_post"] = (d["near"] & d["post"]).astype(int)
    fit = _fit(["near_post"] + (_quake_terms(d) if quake_control else []), d)
    return {
        "label": label,
        "control": control,
        "baseline": baseline,
        "quake_control": quake_control,
        "radius_km": radius_km,
        "survey": filters.get("survey") or "both",
        **_coef(fit, "near_post"),
        "n_obs": int(fit._N),
        "n_sites": int(d["site_id"].nunique()),
        "n_near_sites": int(d.loc[d["near"], "site_id"].nunique()),
        "n_comparison_sites": int(d.loc[~d["near"], "site_id"].nunique()),
    }


def ring_estimates(panel: pd.DataFrame, control: str = "kyushu", quake_control: bool = True,
                   baseline: str = "all", rings=RINGS_KM) -> pd.DataFrame:
    """Extra annual % change after the announcement for each distance ring, estimated jointly."""
    d = sample(panel, control, rings[-1][1], baseline)
    names = []
    for lo, hi in rings:
        name = f"ring_{lo}_{hi}"
        d[f"in_{name}"] = d["kumamoto"] & d["distance_to_jasm_km"].between(lo, hi, inclusive="left")
        d[name] = (d[f"in_{name}"] & d["post"]).astype(int)
        names.append(name)
    fit = _fit(names + (_quake_terms(d) if quake_control else []), d)
    return pd.DataFrame([{"ring": f"{lo}–{hi} km", **_coef(fit, name),
                          "n_sites": int(d.loc[d[f"in_{name}"], "site_id"].nunique())}
                         for (lo, hi), name in zip(rings, names)])


def event_study(panel: pd.DataFrame, radius_km: float = TREATMENT_RADIUS_KM, control: str = "kyushu",
                **filters) -> dict:
    """
    Near-vs-comparison gap in annual % change for each year, relative to
    REFERENCE_YEAR, with joint Wald tests that the pre-announcement gaps are
    zero: over all pre-announcement years, and over the years before the
    earthquakes (where the sample has any).
    """
    d = sample(panel, control, radius_km, **filters)
    near = d["kumamoto"] & (d["distance_to_jasm_km"] <= radius_km)
    years = [y for y in sorted(d["year"].unique()) if y != REFERENCE_YEAR]
    for y in years:
        d[f"near_{y}"] = (near & (d["year"] == y)).astype(int)
    fit = _fit([f"near_{y}" for y in years], d)
    rows = [{"year": y, **_coef(fit, f"near_{y}")} for y in years]
    rows.append({"year": REFERENCE_YEAR, "estimate_pp": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": None})
    first_quake = min(EARTHQUAKE_FIRST_VALUATION[s] for s in d["survey"].unique())
    pre = [y for y in years if y < REFERENCE_YEAR]
    pre_quake = [y for y in pre if y < first_quake]
    return {
        "coefficients": sorted(rows, key=lambda r: r["year"]),
        "pretrend": _wald(fit, [f"near_{y}" for y in pre]),
        "pretrend_before_earthquake": _wald(fit, [f"near_{y}" for y in pre_quake]) if pre_quake else None,
    }


def _wald(fit, names: list[str]) -> dict:
    """Joint Wald test (chi-squared) that the named coefficients are all zero."""
    idx = [list(fit._coefnames).index(n) for n in names]
    b = np.asarray(fit.coef())[idx]
    v = np.asarray(fit._vcov)[np.ix_(idx, idx)]
    chi2 = float(b @ np.linalg.solve(v, b))
    return {"chi2": chi2, "df": len(names), "p_value": float(stats.chi2.sf(chi2, len(names)))}


# Specifications, fixed in advance. The primary specification comes first.
SUMMARY_SPECS = [
    ("primary", "Kyushu comparison, all pre-years, earthquake-adjusted", {}),
    ("kyushu_excl_quake", "Kyushu comparison, pre-earthquake years and 2021 only", {"baseline": "excl_quake"}),
    ("kyushu_quake_only", "Kyushu comparison, post-earthquake years only (inflated by the dip)",
     {"baseline": "quake_only", "quake_control": False}),
    ("kyushu_unadjusted", "Kyushu comparison, no earthquake adjustment", {"quake_control": False}),
    ("kyushu_no_jul2021", "Kyushu comparison, without the July 2021 valuation (possible anticipation)",
     {"exclude": (("L02", 2021),)}),
    ("kyushu_l01", "Kyushu comparison, January survey only", {"survey": "L01"}),
    ("kyushu_l02", "Kyushu comparison, July survey only", {"survey": "L02"}),
    ("kyushu_no_intensity7", "Kyushu comparison, without Mashiki and Nishihara (intensity 7)",
     {"exclude_munis": INTENSITY_7_MUNIS}),
    ("kyushu_5km", "Kyushu comparison, within 5 km", {"radius_km": 5}),
    ("kyushu_15km", "Kyushu comparison, within 15 km", {"radius_km": 15}),
    ("kumamoto_unadjusted", "Rest of Kumamoto, no earthquake adjustment (original design)",
     {"control": "kumamoto", "quake_control": False}),
    ("kumamoto_adjusted", "Rest of Kumamoto, earthquake-adjusted", {"control": "kumamoto"}),
    ("kumamoto_excl_quake", "Rest of Kumamoto, pre-earthquake years and 2021 only",
     {"control": "kumamoto", "baseline": "excl_quake"}),
    ("kumamoto_no_city", "Rest of Kumamoto, earthquake-adjusted, without Kumamoto City",
     {"control": "kumamoto", "exclude_kumamoto_city": True}),
]
# The headline range spans these: both comparison groups under both credible
# baselines (earthquake-adjusted, and pre-earthquake + 2021).
HEADLINE_SPECS = ("primary", "kyushu_excl_quake", "kumamoto_adjusted", "kumamoto_excl_quake")

RING_SPECS = [
    ("primary", "Kyushu comparison, earthquake-adjusted", {}),
    ("kyushu_excl_quake", "Kyushu comparison, pre-earthquake years and 2021 only", {"baseline": "excl_quake"}),
    ("kumamoto_adjusted", "Kumamoto plots beyond 30 km, earthquake-adjusted", {"control": "kumamoto"}),
    ("kumamoto_unadjusted", "Kumamoto plots beyond 30 km, no adjustment (original design)",
     {"control": "kumamoto", "quake_control": False}),
]

EVENT_STUDY_SPECS = [
    ("primary", "Kyushu comparison", {}),
    ("kumamoto", "Rest of Kumamoto (original design)", {"control": "kumamoto"}),
    ("primary_l01", "Kyushu comparison, January survey", {"survey": "L01"}),
    ("primary_l02", "Kyushu comparison, July survey", {"survey": "L02"}),
]


def cumulative_change(prices: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Price change from each survey's 2021 valuation (last before the announcement) to its latest."""
    yearly = prices[prices["source"] == "yearly"]
    out = []
    for survey, sub in yearly.groupby("survey"):
        last = sub["year"].max()
        start = sub[sub["year"] == HISTORY_RELEASE_YEAR].set_index("plot_id")["price"].rename("price_first")
        end = sub[sub["year"] == last].set_index("plot_id")
        cols = ["survey", "pref_code", "muni_code", "land_use", "planning_area", "latitude", "longitude", "price"]
        out.append(end[cols].join(start, how="inner").rename(columns={"price": "price_last"}))
    plots = pd.concat(out)
    plots["municipality"] = plots["muni_code"].map(config.MUNI_NAMES).fillna(plots["muni_code"])
    plots["distance_to_jasm_km"] = geo_utils.distance_to_jasm_km(plots)
    plots["control_eligible"] = plots.index.isin(panel.loc[panel["control_eligible"], "plot_id"])
    plots["cum_change"] = (plots["price_last"] / plots["price_first"] - 1) * 100
    return plots.drop(columns="muni_code").reset_index()


# ── Figures ───────────────────────────────────────────────────────────────────
def _mark_events(ax, survey: str | None = None) -> None:
    """Mark the 2016 earthquakes, the fab announcement and the Phase 2 announcement.
    Pooled charts shade years in which one survey had been valued after an
    event and the other had not."""
    ymax = ax.get_ylim()[1]
    for first, text in ((EARTHQUAKE_FIRST_VALUATION, "Kumamoto\nearthquakes"),
                        (PHASE2_FIRST_VALUATION, "Phase 2\nannounced")):
        if survey:
            x = first[survey] - 0.5
            ax.axvline(x, color=plot_style.TEXT_SECONDARY, linewidth=1, linestyle=":")
        else:
            x = min(first.values()) - 0.5
            ax.axvspan(x, max(first.values()) - 0.5, color=plot_style.GRID, alpha=0.7, linewidth=0)
        ax.text(x + 0.1, ymax, text, fontsize=8, color=plot_style.TEXT_SECONDARY, va="top")
    announced = config.FIRST_POST_VALUATION_YEAR - 0.5
    ax.axvline(announced, color=plot_style.TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(announced + 0.1, ymax, "Fab\nannounced", fontsize=8, color=plot_style.TEXT_SECONDARY, va="top")


def plot_distance_bands(table: pd.DataFrame, groups: pd.DataFrame) -> None:
    fig, axes = plot_style.plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, facecolor=plot_style.SURFACE)
    years = sorted(table["year"].unique())
    for ax, survey in zip(axes, ("L01", "L02")):
        plot_style.style_axes(ax)
        ax.axhline(0, color=plot_style.TEXT_SECONDARY, linewidth=0.8)
        sub = table[table["survey"] == survey]
        for (_, _, label), color in zip(BANDS, plot_style.DISTANCE_RAMP):
            band = sub[sub["band"] == label]
            n = int(band.loc[band["year"] == band["year"].max(), "n_plots"].iloc[0])
            ax.plot(band["year"], band["mean_pct_change"], color=color, linewidth=2,
                    marker="o", markersize=4, label=f"{label} ({n} plots)")
        ctrl = groups[(groups["group"] == "Kyushu comparison plots") & (groups["survey"] == survey)]
        ax.plot(ctrl["year"], ctrl["mean_pct_change"], color=plot_style.TEXT_SECONDARY, linewidth=1.5,
                linestyle="--", label=f"Kyushu comparison ({int(ctrl['n_plots'].iloc[-1])} plots)")
        ax.set_xlim(years[0] - 0.5, years[-1] + 0.5)
        ax.set_xticks(years[::2])
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(title="Distance from fab", frameon=False, fontsize=7.5, title_fontsize=8,
                  loc="upper left", bbox_to_anchor=(0.0, 0.82))
        ax.set_title(f"{SURVEY_LABELS[survey]}, latest {int(sub['year'].max())}",
                     loc="left", fontsize=10, color=plot_style.TEXT)
    # Label events once both panels are drawn, so the shared y-limit is final.
    for ax, survey in zip(axes, ("L01", "L02")):
        _mark_events(ax, survey)
    axes[0].set_ylabel("Mean annual price change (%)")
    fig.suptitle("Land near the TSMC fab took off after the announcement, in both official surveys",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plot_style.TEXT)
    fig.text(0.01, 0.905, "Mean year-on-year price change of Kumamoto benchmark plots by distance from the JASM fab, "
             "and of comparable plots elsewhere in Kyushu", fontsize=9, color=plot_style.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(BANDS_FIGURE, dpi=150, facecolor=plot_style.SURFACE, bbox_inches="tight", pad_inches=0.15)
    plot_style.plt.close(fig)


def plot_event_study(series: dict[str, list[dict]], radius_km: float) -> None:
    fig, ax = plot_style.figure(8.5, 4.8)
    ax.axhline(0, color=plot_style.TEXT_SECONDARY, linewidth=0.8)
    offsets = np.linspace(-0.2, 0.2, len(series))
    for (label, rows), color, dx in zip(series.items(), plot_style.CATEGORICAL, offsets):
        es = pd.DataFrame(rows)
        ax.errorbar(es["year"] + dx, es["estimate_pp"],
                    yerr=[es["estimate_pp"] - es["ci_low"], es["ci_high"] - es["estimate_pp"]],
                    fmt="o", color=color, ecolor=color, elinewidth=1.3, capsize=2, markersize=4.5, label=label)
    _mark_events(ax)
    years = sorted({r["year"] for rows in series.values() for r in rows})
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("Extra annual price change (pp)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.85))
    plot_style.title(ax, f"Kumamoto plots within {radius_km:g} km of the fab vs comparison plots",
                     f"Event-study estimates relative to {REFERENCE_YEAR}, plot and survey-by-year fixed effects, "
                     "95% CI clustered by site")
    plot_style.save(fig, EVENT_STUDY_FIGURE)


def plot_map(plots: pd.DataFrame, radius_km: float) -> None:
    first, last = HISTORY_RELEASE_YEAR, max(config.YEARS[-1], config.L02_YEARS[-1])
    pts = geo_utils.project(geo_utils.to_gdf(plots))
    admin = load_admin_boundaries()
    fab = geo_utils.project(geo_utils.to_gdf(pd.DataFrame(
        {"latitude": [config.JASM_COORDINATES[0]], "longitude": [config.JASM_COORDINATES[1]]})))

    fig, ax = plot_style.figure(7.5, 7.5)
    ax.grid(False)
    admin.plot(ax=ax, color=plot_style.NEUTRAL, edgecolor="white", linewidth=0.5)
    # Diverging around 0 on a linear scale: red for declines, blue for rises.
    vmin = min(-10.0, float(np.floor(pts["cum_change"].min() / 10) * 10))
    vmax = float(np.ceil(pts["cum_change"].max() / 10) * 10)
    zero = -vmin / (vmax - vmin)
    cmap = LinearSegmentedColormap.from_list("div", [
        (0.0, plot_style.NEGATIVE), (zero, plot_style.NEUTRAL),
        (zero + (1 - zero) * 0.35, plot_style.SERIES), (1.0, plot_style.DISTANCE_RAMP[0]),
    ])
    norm = Normalize(vmin=vmin, vmax=vmax)
    markers = {"L01": "o", "L02": "s"}
    for survey, marker in markers.items():
        sub = pts[pts["survey"] == survey].sort_values("cum_change")
        ax.scatter(sub.geometry.x, sub.geometry.y, c=sub["cum_change"], cmap=cmap, norm=norm, s=20,
                   marker=marker, edgecolors="white", linewidths=0.4)
    fab.buffer(radius_km * 1000).boundary.plot(ax=ax, color=plot_style.TEXT_SECONDARY, linewidth=1, linestyle="--")
    fab.plot(ax=ax, marker="*", color=plot_style.TEXT, markersize=220, edgecolor="white", linewidth=0.8)
    x, y = fab.geometry.iloc[0].x, fab.geometry.iloc[0].y
    ax.annotate("JASM fab", (x, y), xytext=(12, 8), textcoords="offset points", fontsize=9, color=plot_style.TEXT)
    ax.annotate(f"{radius_km:g} km", (x + radius_km * 1000 * 0.72, y - radius_km * 1000 * 0.72),
                fontsize=8, color=plot_style.TEXT_SECONDARY)
    ax.set_axis_off()
    ax.legend(handles=[Line2D([], [], marker=m, linestyle="", color=plot_style.TEXT_SECONDARY, markersize=6,
                              label=SURVEY_LABELS[s]) for s, m in markers.items()],
              frameon=False, fontsize=8, loc="lower left")
    sm = plot_style.plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.01)
    cbar.set_ticks([t for t in (-10, 0, 20, 40, 60, 80, 100, 120, 140) if norm.vmin <= t <= norm.vmax])
    cbar.set_label(f"Price change {first}–{last} (%)", color=plot_style.TEXT_SECONDARY, fontsize=9)
    cbar.ax.tick_params(colors=plot_style.TEXT_SECONDARY, labelsize=8)
    cbar.outline.set_visible(False)
    plot_style.title(ax, f"Cumulative price change {first}–{last}",
                     f"{len(pts)} Kumamoto benchmark plots valued in both {first} and {last}, January and July surveys")
    plot_style.save(fig, MAP_FIGURE)


# ── Main ──────────────────────────────────────────────────────────────────────
def run() -> dict:
    log.info("Estimating the fab's effect on land prices.")
    prices = load_prices()
    panel = build_panel(prices)
    if not panel["control_eligible"].any():
        raise RuntimeError("No Kyushu comparison plots: run scripts/download_data.py without --kumamoto-only.")
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    panel.drop(columns="band").to_csv(PANEL_PATH, index=False, encoding="utf-8-sig")

    bands = distance_band_table(panel)
    bands.to_csv(DISTANCE_BANDS_PATH, index=False, encoding="utf-8-sig")
    groups = comparison_group_table(panel)
    groups.to_csv(COMPARISON_GROUPS_PATH, index=False, encoding="utf-8-sig")
    plot_distance_bands(bands, groups)

    summary = {key: did_estimate(panel, label=label, **kw) for key, label, kw in SUMMARY_SPECS}
    rings = {key: {"label": label, "rings": ring_estimates(panel, **kw).to_dict(orient="records")}
             for key, label, kw in RING_SPECS}
    event_studies = {key: {"label": label, **event_study(panel, **kw)} for key, label, kw in EVENT_STUDY_SPECS}
    from src import fab_inference  # imports this module, so imported here rather than at the top
    inference = fab_inference.run(panel, summary)
    plot_event_study({event_studies[k]["label"]: event_studies[k]["coefficients"]
                      for k in ("primary", "primary_l01", "kumamoto")}, TREATMENT_RADIUS_KM)

    cumulative = cumulative_change(prices, panel)
    cumulative.to_csv(CUMULATIVE_PATH, index=False, encoding="utf-8-sig")
    plot_map(cumulative[cumulative["pref_code"] == config.KUMAMOTO], TREATMENT_RADIUS_KM)

    headline = [summary[k]["estimate_pp"] for k in HEADLINE_SPECS]
    lo, hi = panel.attrs["control_price_range"]
    results = {
        "treatment_radius_km": TREATMENT_RADIUS_KM,
        "first_post_valuation_year": config.FIRST_POST_VALUATION_YEAR,
        "epicentre": EPICENTRE,
        "comparison_group": {
            "definition": "residential or commercial plots in urbanization-promotion or undivided planning areas "
                          "in Fukuoka, Saga, Nagasaki, Oita, Miyazaki and Kagoshima, with a 2021 price between "
                          f"the {CONTROL_PRICE_PERCENTILES[0]}th and {CONTROL_PRICE_PERCENTILES[1]}th percentile "
                          "of Kumamoto plots within 10 km of the fab",
            "price_range_yen_per_m2": [lo, hi],
            "n_sites": int(panel.loc[panel["control_eligible"], "site_id"].nunique()),
        },
        "summary": summary,
        "headline_range": {"low": min(headline), "high": max(headline), "specs": list(HEADLINE_SPECS)},
        "rings": rings,
        "event_studies": event_studies,
        "inference": inference,
    }
    with open(DID_RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=lambda o: o.item())  # numpy scalars
    log.info("Wrote %s and figures in %s.", DID_RESULTS_PATH, config.FIGURES_DIR)

    print()
    print(f"  Comparison group: {results['comparison_group']['n_sites']} Kyushu sites, "
          f"2021 price ¥{lo:,.0f}–¥{hi:,.0f}/m²")
    print()
    print("  Extra annual % change within 10 km after 2021")
    for key, r in summary.items():
        print(f"    {r['label']:<82} {r['estimate_pp']:+5.2f} pp [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
              f"near={r['n_near_sites']} comparison={r['n_comparison_sites']}")
    print(f"  Headline range: {min(headline):+.2f} to {max(headline):+.2f} pp")
    print()
    print("  Spatially robust inference")
    for key, r in inference["municipality_clustered"].items():
        print(f"    {summary[key]['label']:<82} municipality-clustered CI [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
              f"({r['n_treated_clusters']} treated of {r['n_clusters']} clusters)")
    for t in inference["placebo"]:
        print(f"    Placebo test within {t['radius_km']} km: real {t['real_estimate_pp']:+.2f} pp, placebo sd "
              f"{t['placebo_sd']:.2f}, 95th pct {t['placebo_p95']:+.2f}, p = {t['p_value']:.3f} ({t['n_placebos']} sites)")
    for key, r in inference["residual_morans_i"].items():
        print(f"    Residual Moran's I, {summary[key]['label']}: mean {r['mean_morans_i']:.2f}, "
              f"significant in {r['share_significant']:.0%} of survey-years")
    print()
    for key, spec in rings.items():
        print(f"  Rings, {spec['label']}")
        for r in spec["rings"]:
            print(f"    {r['ring']:<9} {r['estimate_pp']:+5.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] sites={r['n_sites']}")
    print()
    print("  Event studies: pre-announcement gaps (pp vs 2021) and joint pre-trend test")
    for key, es in event_studies.items():
        pre = [f"{r['year']}:{r['estimate_pp']:+.1f}" for r in es["coefficients"] if r["year"] < REFERENCE_YEAR]
        post = [f"{r['year']}:{r['estimate_pp']:+.1f}" for r in es["coefficients"] if r["year"] > REFERENCE_YEAR]
        bq = es["pretrend_before_earthquake"]
        print(f"    {es['label']}: pre-trend p={es['pretrend']['p_value']:.3g}"
              + (f", before the earthquakes p={bq['p_value']:.3g} ({bq['df']} years)" if bq else ""))
        print(f"      pre  {' '.join(pre)}")
        print(f"      post {' '.join(post)}")
    return results


if __name__ == "__main__":
    run()
