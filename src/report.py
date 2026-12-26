"""
Every number quoted in the README and the stakeholder notebook, computed from
the pipeline outputs and formatted in one place.

scripts/render_docs.py fills docs/README.template.md with `values()`, and
notebooks/build_findings.py uses the same values in its prose, so the docs
cannot drift from the outputs. Where the prose makes a qualitative claim (for
example "larger than every placebo"), `values()` checks that the outputs
still support it and raises if they do not, so a re-run that changes the
picture forces the wording to be revisited.
"""

import json
import os

import numpy as np
import pandas as pd

from src import config, train

MINUS = "−"


# ── Formatting ────────────────────────────────────────────────────────────────
def signed(x: float, digits: int = 1) -> str:
    x = round(float(x), digits) + 0.0   # + 0.0 turns -0.0 into 0.0
    return f"{x:+.{digits}f}".replace("-", MINUS)


def unsigned(x: float, digits: int = 1) -> str:
    x = round(float(x), digits) + 0.0
    return f"{x:.{digits}f}".replace("-", MINUS)


def pp(x: float, digits: int = 1) -> str:
    return f"{signed(x, digits)} pp"


def interval(lo: float, hi: float, digits: int = 1) -> str:
    return f"{signed(lo, digits)} to {signed(hi, digits)}"


def pvalue(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def pct(x: float, digits: int = 1) -> str:
    return f"{signed(x, digits)}%"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


class ClaimNoLongerHolds(AssertionError):
    pass


def require(condition: bool, claim: str) -> None:
    if not condition:
        raise ClaimNoLongerHolds(f"The docs say: {claim!r}, but the outputs no longer support it. Update the wording.")


# ── Loading ───────────────────────────────────────────────────────────────────
def load(root: str = config.OUTPUT_ROOT) -> dict:
    analysis = os.path.join(root, "data", "analysis")
    processed = os.path.join(root, "data", "processed")

    def csv(name: str, folder: str = analysis) -> pd.DataFrame:
        return pd.read_csv(os.path.join(folder, name), encoding="utf-8-sig")

    with open(os.path.join(analysis, "did_results.json"), encoding="utf-8") as fh:
        did = json.load(fh)
    with open(os.path.join(analysis, "spatial_diagnostics.json"), encoding="utf-8") as fh:
        diagnostics = json.load(fh)
    return {
        "did": did, "diagnostics": diagnostics,
        "groups": csv("comparison_groups.csv"), "bands": csv("distance_bands.csv"),
        "cumulative": csv("cumulative_change.csv"), "common": csv("common_sites.csv", processed),
        "comparison": csv("model_comparison.csv"), "backtest": csv("backtest.csv"),
        "importance": csv("permutation_importance.csv"), "ablation": csv("location_ablation.csv"),
    }


def required_paths(root: str = config.OUTPUT_ROOT) -> list[str]:
    analysis = os.path.join(root, "data", "analysis")
    names = ["did_results.json", "spatial_diagnostics.json", "comparison_groups.csv", "distance_bands.csv",
             "cumulative_change.csv", "model_comparison.csv", "backtest.csv", "permutation_importance.csv",
             "location_ablation.csv"]
    return [os.path.join(analysis, n) for n in names] + [os.path.join(root, "data", "processed", "common_sites.csv")]


# ── Fab impact ────────────────────────────────────────────────────────────────
def _fab_values(out: dict) -> dict:
    did = out["did"]
    s, rings, es, inf = did["summary"], did["rings"], did["event_studies"], did["inference"]
    v = {}
    radius = did["treatment_radius_km"]
    group = did["comparison_group"]
    lo, hi = group["price_range_yen_per_m2"]
    v.update(radius=str(radius), n_kyushu_sites=f"{group['n_sites']:,}",
             control_price_low=f"¥{lo:,.0f}", control_price_high=f"¥{hi:,.0f}",
             n_near_sites=str(s["primary"]["n_near_sites"]),
             n_obs=f"{s['primary']['n_obs']:,}", n_sites=f"{s['primary']['n_sites']:,}")

    # Headline range and the primary estimate.
    head = did["headline_range"]
    v["headline_low"], v["headline_high"] = unsigned(head["low"]), unsigned(head["high"])
    p = s["primary"]
    v["primary"], v["primary_ci"] = pp(p["estimate_pp"]), interval(p["ci_low"], p["ci_high"])
    v["old_estimate"] = pp(s["kumamoto_unadjusted"]["estimate_pp"])
    require(abs(s["kumamoto_unadjusted"]["estimate_pp"] - head["high"]) < 0.15,
            "the original estimate is at the top of the range")

    # Rings.
    ring_specs = list(rings)
    first_ring = {k: rings[k]["rings"][0] for k in ring_specs}
    second_ring = {k: rings[k]["rings"][1] for k in ring_specs}
    headline_rings = [k for k in ring_specs if k != "kumamoto_unadjusted"]
    r05 = [first_ring[k]["estimate_pp"] for k in headline_rings]
    r510 = [second_ring[k]["estimate_pp"] for k in headline_rings]
    v["ring05_primary"] = pp(first_ring["primary"]["estimate_pp"])
    v["ring05_primary_ci"] = interval(first_ring["primary"]["ci_low"], first_ring["primary"]["ci_high"])
    v["ring05_low"], v["ring05_high"] = unsigned(min(r05)), unsigned(max(r05))
    v["ring510_low"], v["ring510_high"] = unsigned(min(r510)), unsigned(max(r510))
    v["n_sites_05"] = str(first_ring["primary"]["n_sites"])
    require(all(rings[k]["rings"][1]["ci_low"] > 0 for k in ring_specs), "the 5–10 km ring is positive in every comparison")
    outer = [r for r in rings["primary"]["rings"][2:]]
    require(all(r["estimate_pp"] < 1.0 for k in ring_specs for r in rings[k]["rings"][2:]),
            "no ring beyond 10 km shows more than 1 pp of extra growth")
    require(all(r["estimate_pp"] < 0 for r in outer), "beyond 10 km the Kyushu-comparison rings are negative")
    v["outer_kyushu_low"] = pp(min(r["estimate_pp"] for r in outer))
    v["outer_kyushu_high"] = pp(max(r["estimate_pp"] for r in outer))
    kum_outer = [r["estimate_pp"] for r in rings["kumamoto_adjusted"]["rings"][2:]]
    v["outer_kumamoto_low"], v["outer_kumamoto_high"] = pp(min(kum_outer)), pp(max(kum_outer))

    ring_names = [r["ring"] for r in rings["primary"]["rings"]]
    rows = []
    for name_i, ring in enumerate(ring_names):
        row = [ring]
        for k in ring_specs:
            r = rings[k]["rings"][name_i]
            cell = f"{pp(r['estimate_pp'])} ({interval(r['ci_low'], r['ci_high'])})"
            row.append(f"**{cell}**" if r["p_value"] < 0.05 and r["estimate_pp"] > 0 else cell)
        row.append(str(rings["primary"]["rings"][name_i]["n_sites"]))
        rows.append(row)
    v["ring_table"] = markdown_table(["Distance from the fab"] + [rings[k]["label"] for k in ring_specs] + ["Kumamoto sites"],
                                     rows)

    # Every summary specification, with site-clustered intervals.
    rows = [[(f"**{spec['label']}**" if key == "primary" else spec["label"]),
             (f"**{pp(spec['estimate_pp'])}**" if key == "primary" else pp(spec["estimate_pp"])),
             interval(spec["ci_low"], spec["ci_high"]), str(spec["n_near_sites"]), f"{spec['n_comparison_sites']:,}"]
            for key, spec in s.items()]
    v["summary_table"] = markdown_table(["Specification (within 10 km unless stated)", "Extra annual growth",
                                         "95% CI (site-clustered)", "Near sites", "Comparison sites"], rows)
    for key in ("kyushu_excl_quake", "kyushu_quake_only", "kyushu_unadjusted", "kyushu_no_jul2021", "kyushu_l01",
                "kyushu_l02", "kyushu_no_intensity7", "kyushu_5km", "kyushu_15km", "kumamoto_adjusted",
                "kumamoto_excl_quake", "kumamoto_no_city"):
        v[key] = pp(s[key]["estimate_pp"])
    require(s["kyushu_quake_only"]["estimate_pp"] > s["kyushu_excl_quake"]["estimate_pp"],
            "a dip-years-only baseline inflates the estimate")
    require(s["kumamoto_excl_quake"]["estimate_pp"] < s["kumamoto_unadjusted"]["estimate_pp"],
            "excluding the dip years lowers the Kumamoto-comparison estimate")

    # Inference.
    muni = inf["municipality_clustered"]
    rows = [[s[k]["label"], pp(m["estimate_pp"]), interval(s[k]["ci_low"], s[k]["ci_high"]),
             interval(m["ci_low"], m["ci_high"]), f"{m['n_clusters']} ({m['n_treated_clusters']})"]
            for k, m in muni.items()]
    v["muni_table"] = markdown_table(["Specification", "Estimate", "95% CI, clustered by site",
                                      "95% CI, clustered by municipality", "Municipalities (near the fab)"], rows)
    v["n_treated_munis"] = str(muni["primary"]["n_treated_clusters"])
    v["primary_muni_ci"] = interval(muni["primary"]["ci_low"], muni["primary"]["ci_high"])
    require(all(m["ci_low"] > 0 for m in muni.values()), "every headline interval excludes zero with municipality clustering")

    placebo = {t["radius_km"]: t for t in inf["placebo"]}
    p10, p5 = placebo[radius], placebo[5]
    v["n_placebos"] = str(p10["n_placebos"])
    v["placebo10_p"], v["placebo5_p"] = f"{p10['p_value']:.3f}", f"{p5['p_value']:.3f}"
    v["placebo10_sd"], v["placebo5_sd"] = unsigned(p10["placebo_sd"]), unsigned(p5["placebo_sd"])
    v["placebo10_p95"], v["placebo5_p95"] = pp(p10["placebo_p95"]), pp(p5["placebo_p95"])
    v["placebo10_larger"] = str(int(np.sum(np.abs(p10["estimates"]) >= abs(p10["real_estimate_pp"]))))
    require(p5["real_estimate_pp"] > max(p5["estimates"]), "the 5 km estimate is larger than every placebo")
    require(p10["p_value"] > 0.05, "the 10 km average is not significant against the placebos")
    moran = inf["residual_morans_i"]["primary"]
    v["resid_moran"] = unsigned(moran["mean_morans_i"], 2)
    require(moran["share_significant"] == 1.0, "residuals are spatially correlated in every survey-year")

    # Event studies.
    def coefs(key: str) -> dict:
        return {c["year"]: c for c in es[key]["coefficients"]}

    prim, kum, l01, l02 = coefs("primary"), coefs("kumamoto"), coefs("primary_l01"), coefs("primary_l02")
    v["es_kyushu_2014"], v["es_kyushu_2015"] = pp(prim[2014]["estimate_pp"]), pp(prim[2015]["estimate_pp"])
    quake_years = range(2016, 2021)
    v["es_kyushu_quake_max"] = unsigned(max(abs(prim[y]["estimate_pp"]) for y in quake_years))
    v["es_kumamoto_quake_mean"] = pp(np.mean([kum[y]["estimate_pp"] for y in quake_years]))
    v["es_kumamoto_2014"], v["es_kumamoto_2015"] = pp(kum[2014]["estimate_pp"]), pp(kum[2015]["estimate_pp"])
    v["pretrend_kyushu"] = pvalue(es["primary"]["pretrend"]["p_value"])
    v["pretrend_kyushu_prequake"] = pvalue(es["primary"]["pretrend_before_earthquake"]["p_value"])
    v["pretrend_kumamoto"] = pvalue(es["kumamoto"]["pretrend"]["p_value"])
    v["pretrend_kumamoto_prequake"] = pvalue(es["kumamoto"]["pretrend_before_earthquake"]["p_value"])
    v["pretrend_l02"] = pvalue(es["primary_l02"]["pretrend"]["p_value"])
    require(es["primary"]["pretrend"]["p_value"] < 0.05 and es["kumamoto"]["pretrend"]["p_value"] < 0.05,
            "pre-trends are rejected in both comparison groups")
    require(es["kumamoto"]["pretrend_before_earthquake"]["p_value"] > 0.05,
            "before the earthquake, near plots moved with the rest of Kumamoto")
    post = {y: c for y, c in prim.items() if y >= did["first_post_valuation_year"]}
    peak = max(post.values(), key=lambda c: c["estimate_pp"])
    v["es_peak"], v["es_peak_year"] = pp(peak["estimate_pp"]), str(peak["year"])
    last = max(post)
    v["last_year"] = str(last)
    v["es_last"], v["es_last_ci"] = pp(prim[last]["estimate_pp"]), interval(prim[last]["ci_low"], prim[last]["ci_high"])
    v["es_last_l02"] = pp(l02[last]["estimate_pp"])
    v["es_last_l02_ci"] = interval(l02[last]["ci_low"], l02[last]["ci_high"])
    v["es_last_l01"] = pp(l01[last]["estimate_pp"])
    require(prim[last]["estimate_pp"] < peak["estimate_pp"] / 2, "the premium has fallen to under half its peak")
    return v


def _descriptive_values(out: dict) -> dict:
    v = {}
    groups = out["groups"]
    years = sorted(y for y in groups["year"].unique() if y >= 2021)
    order = list(dict.fromkeys(groups["group"]))
    rows = []
    for survey, label in (("L01", "January"), ("L02", "July")):
        g = groups[groups["survey"] == survey].pivot(index="group", columns="year", values="mean_pct_change")
        n = groups[groups["survey"] == survey].groupby("group")["n_plots"].max()
        for name in order:
            cells = [pct(g.loc[name, y]) for y in years]
            rows.append([f"{name}, {label} ({n[name]:,} plots)"] + cells)
    v["groups_table"] = markdown_table(["Mean annual change"] + [str(y) for y in years], rows)

    bands = out["bands"]
    near5 = bands[bands["band"] == "0–5 km"].set_index(["survey", "year"])["mean_pct_change"]
    peak = near5.idxmax()
    v["near5_peak"], v["near5_peak_when"] = pct(near5[peak]), f"{'January' if peak[0] == 'L01' else 'July'} {peak[1]}"
    last_l02 = near5.loc["L02"].index.max()
    v["near5_last_l02"], v["near5_last_l02_year"] = pct(near5.loc[("L02", last_l02)]), str(last_l02)

    cum = out["cumulative"]
    cum = cum[~cum["plot_id"].isin(out["common"]["l02_plot_id"])]   # each site once
    kum = cum[cum["pref_code"] == int(config.KUMAMOTO)]
    near = kum["distance_to_jasm_km"] <= 10
    urban = (kum["land_use"] == "residential") & (kum["planning_area"] == "urbanization") \
        & kum["distance_to_jasm_km"].between(10, 30, inclusive="right")
    v["cum_near"] = pct(kum.loc[near, "cum_change"].median())
    v["cum_urban"] = pct(kum.loc[urban, "cum_change"].median())
    v["cum_rest"] = pct(kum.loc[~near, "cum_change"].median())
    v["cum_kyushu"] = pct(cum.loc[cum["control_eligible"], "cum_change"].median())
    v["n_cum_near"], v["n_cum_urban"] = str(int(near.sum())), str(int(urban.sum()))
    return v


# ── Models ────────────────────────────────────────────────────────────────────
MODEL_SPLITS = ["unseen_plots", "unseen_areas", "external_l02", "forecast", "external_l02_forecast", "random_rows"]
SPLIT_HEADERS = ["Unseen plots", "Unseen areas", "July-survey plots, same years", "Forecast 2025–26",
                 "July-survey plots, forecast 2025–26", "Random rows (reference only)"]
TABLE_MODELS = ["damped_persistence", "same_year_neighbours", "random_forest", "random_forest_no_location", "xgboost"]


def _difference(row) -> str:
    cell = f"{signed(row['mae_vs_persistence'], 2)} ({interval(row['mae_vs_persistence_lo'], row['mae_vs_persistence_hi'], 2)})"
    return f"**{cell}**" if row["mae_vs_persistence_hi"] < 0 else cell


def _model_values(out: dict) -> dict:
    v = {}
    c = out["comparison"].set_index(["split", "model_key"])
    rows = [["Persistence: MAE (pp)"] + [unsigned(c.loc[(s, "persistence"), "mae"], 2) for s in MODEL_SPLITS]]
    for key in TABLE_MODELS:
        rows.append([train.CANDIDATES[key]] + [_difference(c.loc[(s, key)]) if (s, key) in c.index else "n/a"
                                               for s in MODEL_SPLITS])
    v["model_table"] = markdown_table(["MAE minus persistence's (pp, 95% CI)"] + SPLIT_HEADERS, rows)
    v["n_model_rows"] = f"{int(c.loc[('unseen_plots', 'persistence'), 'n']):,}"
    v["n_external_rows"] = f"{int(c.loc[('external_l02', 'persistence'), 'n']):,}"
    for split in ("unseen_plots", "unseen_areas", "forecast", "external_l02", "external_l02_forecast"):
        r = c.loc[(split, "random_forest")]
        v[f"rf_{split}"] = signed(r["mae_vs_persistence"], 2)
        v[f"rf_{split}_ci"] = interval(r["mae_vs_persistence_lo"], r["mae_vs_persistence_hi"], 2)
    forecast_like = c.loc[c.index.get_level_values("split").isin(["forecast", "external_l02_forecast"])]
    require((forecast_like["mae_vs_persistence"] >= 0).all(), "no candidate beats persistence when forecasting")
    beats = c[(c["mae_vs_persistence_hi"] < 0)]
    require(beats.empty, "no candidate is significantly better than persistence on any split")
    harder = c[c.index.get_level_values("split").isin(["unseen_areas", "external_l02", "forecast", "external_l02_forecast"])
               & (c.index.get_level_values("model_key") != "persistence")]
    require((harder["mae_vs_persistence_lo"] > 0).all(),
            "in unseen areas, on the July survey's plots and in forecasts every model is worse than persistence")
    nearest = c.xs("same_year_neighbours", level="model_key")
    require((nearest["mae_vs_persistence_lo"] > 0).all(), "the nearest-plots baseline is worse than persistence")
    v["r2_persistence_unseen"] = unsigned(c.loc[("unseen_plots", "persistence"), "r2"], 2)
    v["r2_rf_unseen"] = unsigned(c.loc[("unseen_plots", "random_forest"), "r2"], 2)

    bt = out["backtest"]
    origins = bt[(bt["scope"] == "origin") & (bt["model_key"] != "persistence")]
    v["n_origins"] = str(origins[["survey", "origin"]].drop_duplicates().shape[0])
    v["n_origin_wins"] = str(int((origins["mae_vs_persistence_hi"] < 0).sum()))
    v["n_origin_comparisons"] = str(len(origins))
    pooled = bt[bt["scope"] == "pooled"]
    rows = []
    for survey, label in (("L01", "January survey, origins 2021–2025"), ("L02", "July survey, origins 2017–2025")):
        p = pooled[pooled["survey"] == survey].set_index("model_key")
        rows.append([label, unsigned(p.loc["persistence", "mae"], 2)]
                    + [_difference(p.loc[k]) for k in ("damped_persistence", "linear", "random_forest",
                                                      "random_forest_no_location")])
    v["backtest_table"] = markdown_table(
        ["Pooled over origins", "Persistence MAE (pp)", "Damped persistence", "Linear regression",
         "Random Forest", "Random Forest without location"], rows)

    imp = out["importance"].set_index("feature")["mean"]
    from src.evaluate import LOCATION_GROUP   # avoids importing the plotting stack for the other values
    v["imp_lag"], v["imp_location"] = unsigned(imp["Last year's % change"], 2), unsigned(imp[LOCATION_GROUP], 2)
    ab = out["ablation"].set_index("features")
    v["ablation_model"] = ab.loc["all features", "model"]
    v["ablation_mae_all"], v["ablation_mae_noloc"] = unsigned(ab.loc["all features", "mae"], 2), unsigned(ab.loc["without location", "mae"], 2)
    v["ablation_mae_persistence"] = unsigned(ab.loc["-", "mae"], 2)
    require(ab.loc["without location", "mae"] > ab.loc["all features", "mae"] > ab.loc["-", "mae"],
            "location features help the model, which still trails persistence")

    obs = out["diagnostics"]["observed_change"]["by_year"]
    v["moran_obs_low"] = unsigned(min(y["morans_i"] for y in obs.values()), 2)
    v["moran_obs_high"] = unsigned(max(y["morans_i"] for y in obs.values()), 2)
    return v


def values(root: str = config.OUTPUT_ROOT) -> dict:
    out = load(root)
    return {**_fab_values(out), **_descriptive_values(out), **_model_values(out)}
