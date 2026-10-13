"""
Inference for the fab-impact estimates that allows for spatial dependence.

All treated plots sit in one area around the fab, so their price changes
share local shocks. Clustering by site (the default in fab_impact) treats them
as independent and overstates precision. This module adds:

  municipality   intervals clustered by municipality, allowing for shocks
                 shared by all plots in a town. Only 9 municipalities contain
                 treated plots, so these intervals are approximate. (A
                 wild-cluster bootstrap is not used: with so few treated
                 clusters it is unreliable, and here it returned p = 0.)
  placebo        randomization inference. The same specification is
                 re-estimated around many placebo "fab" sites placed among the
                 comparison plots elsewhere in Kyushu. The share of placebo
                 estimates at least as large as the real one is a p-value
                 that makes no independence assumption across nearby plots.
  residuals      Moran's I of the regression residuals by year: how much
                 spatial correlation remains after the fixed effects.
"""

import os

import numpy as np
import pandas as pd

from src import config, fab_impact, geo_utils, plot_style, spatial_diagnostics

N_PLACEBOS = 300
MIN_PLACEBO_SITES = {10: 10, 5: 5}   # radius_km -> minimum comparison sites around a placebo centre
PLACEBO_FIGURE = os.path.join(config.FIGURES_DIR, "placebo_distribution.png")


def municipality_clustered(panel: pd.DataFrame, **spec) -> dict:
    """Re-estimate a summary specification with errors clustered by municipality."""
    d = fab_impact.sample(panel, spec.get("control", "kyushu"), spec.get("radius_km", fab_impact.TREATMENT_RADIUS_KM),
                          spec.get("baseline", "all"))
    radius = spec.get("radius_km", fab_impact.TREATMENT_RADIUS_KM)
    d["near_post"] = (d["kumamoto"] & (d["distance_to_jasm_km"] <= radius) & d["post"]).astype(int)
    d["muni_id"] = pd.factorize(d["muni_code"])[0]
    terms = ["near_post"] + (fab_impact._quake_terms(d) if spec.get("quake_control", True) else [])
    fit = fab_impact._fit(terms, d, vcov={"CRV1": "muni_id"})
    near = d["kumamoto"] & (d["distance_to_jasm_km"] <= radius)
    return {**fab_impact._coef(fit, "near_post"), "n_clusters": int(d["muni_id"].nunique()),
            "n_treated_clusters": int(d.loc[near, "muni_code"].nunique())}


def placebo_test(panel: pd.DataFrame, real_estimate: float, radius_km: float, seed: int = 0) -> dict:
    """
    Re-estimate the near_post coefficient around placebo centres drawn from the
    comparison plots (never Kumamoto), using only comparison plots.
    """
    controls = panel[panel["control_eligible"]].copy()
    sites = controls.drop_duplicates("site_id")[["site_id", "latitude", "longitude"]].reset_index(drop=True)
    xy = geo_utils.project(geo_utils.to_gdf(sites)).geometry
    coords = np.column_stack([xy.x, xy.y])
    rng = np.random.default_rng(seed)
    estimates = []
    for i in rng.permutation(len(sites)):
        if len(estimates) == N_PLACEBOS:
            break
        dist = np.hypot(*(coords - coords[i]).T) / 1000.0
        near_sites = set(sites.loc[dist <= radius_km, "site_id"])
        if len(near_sites) < MIN_PLACEBO_SITES[radius_km]:
            continue
        d = controls.copy()
        d["near_post"] = (d["site_id"].isin(near_sites) & d["post"]).astype(int)
        estimates.append(float(fab_impact._fit(["near_post"], d).coef()["near_post"]))
    est = np.array(estimates)
    return {
        "radius_km": radius_km,
        "real_estimate_pp": real_estimate,
        "n_placebos": len(est),
        "placebo_mean": float(est.mean()),
        "placebo_sd": float(est.std(ddof=1)),
        "placebo_p95": float(np.percentile(est, 95)),
        # Share of placebos at least as extreme as the real estimate (two-sided), counting the real one.
        "p_value": float((1 + np.sum(np.abs(est) >= abs(real_estimate))) / (1 + len(est))),
        "estimates": est.round(4).tolist(),
    }


def residual_morans_i(panel: pd.DataFrame, **spec) -> dict:
    """Moran's I of a specification's residuals, computed separately for each survey and year."""
    radius = spec.get("radius_km", fab_impact.TREATMENT_RADIUS_KM)
    d = fab_impact.sample(panel, spec.get("control", "kyushu"), radius, spec.get("baseline", "all"))
    d["near_post"] = (d["kumamoto"] & (d["distance_to_jasm_km"] <= radius) & d["post"]).astype(int)
    terms = ["near_post"] + (fab_impact._quake_terms(d) if spec.get("quake_control", True) else [])
    fit = fab_impact._fit(terms, d)
    kept = np.ones(len(d), dtype=bool)
    kept[list(fit._na_index)] = False   # rows pyfixest dropped (e.g. singleton plots)
    d = d[kept].copy()
    d["residual"] = np.asarray(fit.resid())
    by = {}
    for (survey, year), g in d.groupby(["survey", "year"]):
        if len(g) > 20:
            by[f"{survey}_{year}"] = spatial_diagnostics.compute_morans_i(geo_utils.to_gdf(g), "residual")
    values = [r["morans_i"] for r in by.values()]
    return {"mean_morans_i": float(np.mean(values)), "max_morans_i": float(np.max(values)),
            "share_significant": float(np.mean([r["p_value"] < 0.05 for r in by.values()])), "by_survey_year": by}


def plot_placebos(tests: list[dict]) -> None:
    fig, axes = plot_style.plt.subplots(1, len(tests), figsize=(5.2 * len(tests), 4.2), facecolor=plot_style.SURFACE)
    for ax, t in zip(np.atleast_1d(axes), tests):
        plot_style.style_axes(ax)
        ax.hist(t["estimates"], bins=30, color=plot_style.DISTANCE_RAMP[4], edgecolor=plot_style.SURFACE)
        ax.axvline(t["real_estimate_pp"], color=plot_style.DISTANCE_RAMP[0], linewidth=2)
        ax.text(t["real_estimate_pp"], ax.get_ylim()[1] * 0.95, f"  JASM fab\n  {t['real_estimate_pp']:+.1f} pp",
                color=plot_style.DISTANCE_RAMP[0], fontsize=9, va="top")
        ax.set_xlabel("Estimated extra annual growth (pp)")
        ax.set_title(f"Within {t['radius_km']} km: {t['n_placebos']} placebo sites, p = {t['p_value']:.3f}",
                     loc="left", fontsize=10, color=plot_style.TEXT)
    np.atleast_1d(axes)[0].set_ylabel("Placebo sites")
    fig.suptitle("The fab's estimate against the same estimate around placebo sites elsewhere in Kyushu",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plot_style.TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(PLACEBO_FIGURE, dpi=150, facecolor=plot_style.SURFACE, bbox_inches="tight", pad_inches=0.15)
    plot_style.plt.close(fig)


def run(panel: pd.DataFrame, summary: dict) -> dict:
    specs = dict((key, kw) for key, _, kw in fab_impact.SUMMARY_SPECS)
    clustered = {key: municipality_clustered(panel, **specs[key])
                 for key in (*fab_impact.HEADLINE_SPECS, "kyushu_5km")}
    placebos = [placebo_test(panel, summary["primary"]["estimate_pp"], 10),
                placebo_test(panel, summary["kyushu_5km"]["estimate_pp"], 5)]
    plot_placebos(placebos)
    residuals = {key: residual_morans_i(panel, **specs[key]) for key in ("primary", "kumamoto_adjusted")}
    return {"municipality_clustered": clustered, "placebo": placebos, "residual_morans_i": residuals}
