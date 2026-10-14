"""
Stage 3 (continued) — Rolling-origin backtest

The forecast split in train.py has a single origin (train to 2024, predict
2025-26), so one unusual year can decide it. Here every year is an origin:
train on all valuations up to year t0 and predict t0+1, in each survey
separately.

  January survey (L01)  origins 2021-2025, predicting 2022-2026
  July survey (L02)     origins 2017-2025, predicting 2018-2026

Rows need a previous-year change, so each survey starts one year after its
first valuation. Pre-announcement years are included: they are all a
forecaster had in 2021.

Candidates: persistence, damped persistence (a fitted AR(1)), a linear
regression on last year's change and plot attributes, Random Forest, and
Random Forest without location features. Each candidate's MAE difference
from persistence gets a 95% interval from resampling sites, per origin and
pooled over all origins.

Writes data/analysis/backtest.csv and docs/figures/backtest.png.
"""

import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config, plot_style, train
from src.logging_utils import get_logger

log = get_logger(__name__)


SURVEYS = {"L01": ("January survey (L01)", config.STAGE2_PATH),
           "L02": ("July survey (L02)", config.STAGE2_L02_PATH)}

CANDIDATES = {
    "persistence": train.CANDIDATES["persistence"],
    "damped_persistence": train.CANDIDATES["damped_persistence"],
    "linear": "Linear regression (lag + attributes)",
    "random_forest": train.CANDIDATES["random_forest"],
    "random_forest_no_location": train.CANDIDATES["random_forest_no_location"],
}


class LinearModel:
    """OLS on last year's change and plot attributes; sizes and distances logged, categories one-hot."""

    NUMERIC = ["prev_year_pct_change", "road_width_m", "far", "flood_risk_class", "in_landslide_zone"]
    LOGGED = ["past_year_price", "lot_area_m2", "station_distance_m"]
    CATEGORICAL = ["land_use_code", "zoning_group", "planning_area_code"]

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.NUMERIC].astype(float).assign(**{c: np.log1p(df[c]) for c in self.LOGGED})
        return X.join(df[self.CATEGORICAL].astype(int))

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "LinearModel":
        encode = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore"), self.CATEGORICAL)],
                                   remainder="passthrough")
        self.pipeline_ = make_pipeline(encode, LinearRegression()).fit(self._X(df), y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.predict(self._X(df))


def _make_candidate(key: str):
    return LinearModel() if key == "linear" else train._make_candidate(key)


def load_rows(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} missing. Run stage 2 first.")
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df[df["prev_year_pct_change"].notna()].reset_index(drop=True)


def _rows(survey: str, scope: str, test: pd.DataFrame, preds: dict, **extra) -> list[dict]:
    y = test[config.TARGET_COL]
    return [{"survey": survey, "scope": scope, **extra, "model_key": key, "model": CANDIDATES[key],
             **train._metrics(y, pred), **train.mae_difference(y, pred, preds["persistence"], test["site_id"])}
            for key, pred in preds.items()]


def backtest(survey: str, df: pd.DataFrame) -> list[dict]:
    rows, tests, preds_all = [], [], {key: [] for key in CANDIDATES}
    for origin in range(int(df["valuation_year"].min()), int(df["valuation_year"].max())):
        fit_rows, test = df[df["valuation_year"] <= origin], df[df["valuation_year"] == origin + 1]
        preds = {key: _make_candidate(key).fit(fit_rows, fit_rows[config.TARGET_COL]).predict(test)
                 for key in CANDIDATES}
        rows += _rows(survey, "origin", test, preds, origin=origin, target_year=origin + 1, n_train=len(fit_rows))
        tests.append(test)
        for key, pred in preds.items():
            preds_all[key].append(pred)
    pooled = {key: np.concatenate(p) for key, p in preds_all.items()}
    return rows + _rows(survey, "pooled", pd.concat(tests), pooled)


def plot(results: pd.DataFrame) -> None:
    per_origin = results[(results["scope"] == "origin") & (results["model_key"] != "persistence")]
    models = [k for k in CANDIDATES if k != "persistence"]
    colours = dict(zip(models, plot_style.DISTANCE_RAMP[:1] + plot_style.CATEGORICAL[1:] + [plot_style.TEXT_SECONDARY]))
    fig, axes = plot_style.plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, facecolor=plot_style.SURFACE)
    for ax, (survey, (label, _)) in zip(axes, SURVEYS.items()):
        plot_style.style_axes(ax)
        d = per_origin[per_origin["survey"] == survey]
        for i, key in enumerate(models):
            m = d[d["model_key"] == key]
            x = m["target_year"] + (i - (len(models) - 1) / 2) * 0.15
            err = [m["mae_vs_persistence"] - m["mae_vs_persistence_lo"], m["mae_vs_persistence_hi"] - m["mae_vs_persistence"]]
            ax.errorbar(x, m["mae_vs_persistence"], yerr=err, fmt="o", markersize=4, capsize=2, linewidth=1,
                        color=colours[key], label=CANDIDATES[key])
        ax.axhline(0, color=plot_style.TEXT_SECONDARY, linewidth=0.8)
        ax.set_xticks(sorted(d["target_year"].unique()))
        ax.set_title(label, loc="left", fontsize=10, color=plot_style.TEXT)
        ax.set_xlabel("Forecast year (trained on all earlier years)")
    axes[0].set_ylabel("MAE minus persistence's MAE (pp)\nbelow 0 = better than persistence")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("One-year-ahead forecasts against persistence, every origin (95% intervals from resampling sites)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=plot_style.TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    fig.savefig(config.BACKTEST_FIGURE, dpi=150, facecolor=plot_style.SURFACE, bbox_inches="tight", pad_inches=0.15)
    plot_style.plt.close(fig)


def run() -> pd.DataFrame:
    log.info("Rolling-origin backtest.")
    rows = []
    for survey, (_, path) in SURVEYS.items():
        rows += backtest(survey, load_rows(path))
        log.info("  %s done.", survey)
    results = pd.DataFrame(rows)
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    results.to_csv(config.BACKTEST_PATH, index=False)
    plot(results)
    log.info("Wrote %s and %s.", config.BACKTEST_PATH, config.BACKTEST_FIGURE)

    pooled = results[results["scope"] == "pooled"].set_index(["survey", "model"])
    print()
    print("  Rolling-origin backtest, pooled over origins: MAE and MAE minus persistence's (pp, 95% interval)")
    print(pooled[["mae", "mae_vs_persistence", "mae_vs_persistence_lo", "mae_vs_persistence_hi", "n"]]
          .round(3).to_string())
    return results


if __name__ == "__main__":
    run()
