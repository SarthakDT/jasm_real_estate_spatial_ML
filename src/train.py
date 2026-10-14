"""
Stage 3 — Model training and comparison

Compares Random Forest and XGBoost against naive baselines on
post-announcement valuations (2022-2026) that have a previous-year change.
A Random Forest without location features (distance to the fab, latitude,
longitude) shows how much the models lean on where a plot is. Each candidate
is scored on the same evaluation splits:

  unseen_plots   5-fold CV grouped by plot: predict plots never seen in training
  unseen_areas   8 KMeans spatial blocks, one held out per fold: predict whole
                 areas never seen in training
  forecast       train on 2022-2024, predict 2025 and 2026 (each one year ahead
                 of the latest change the model is given)
  random_rows    plain 5-fold CV over rows. Reported for reference only: the
                 same plot's other years sit in training, so it does not test
                 how well a model generalises to new plots.

In the same-year splits (unseen plots, unseen areas, the July same-year test)
the models learn from other plots' changes in the very year they predict.
Persistence cannot see those, so the nearest-plots baseline (the mean
same-year change of the five nearest training plots) is there to show how much
of a model's edge is that information rather than the model.

Two external tests then score models trained on the January survey (L01) on
the July survey's plots (L02): different plots, different appraisers and a
valuation date six months later. Sites valued by both surveys are left out.

  external_l02           train on L01 2022-2026, test on L02 2022-2026
  external_l02_forecast  train on L01 2022-2024, test on L02 2025-2026

Writes data/analysis/model_comparison.csv (one row per split and candidate,
with each candidate's MAE minus persistence's and a 95% interval for that
difference from resampling sites) and the forecast-split predictions of every
candidate. The better of RF and
XGBoost on the forecast split, fitted on 2022-2024, is saved as the plain
sklearn/xgboost estimator (models/forecast_model.pkl) for Stage 4 to explain
the forecast errors.

The rolling-origin backtest (src/backtest.py) then repeats the forecast test
from every origin year in both surveys.
"""

import math
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

from src import config
from src.logging_utils import get_logger
from src.models import baselines, gbm
from src.spatial_cv import N_BLOCKS, SpatialBlockKFold, assign_spatial_blocks

log = get_logger(__name__)


N_FOLDS = 5

SPLITS = {
    "unseen_plots": "Unseen plots (5-fold, grouped by plot)",
    "unseen_areas": f"Unseen areas ({N_BLOCKS} spatial blocks)",
    "forecast": f"Forecast (train 2022-{config.FORECAST_TRAIN_MAX_YEAR}, predict later years)",
    "random_rows": "Random rows (leaky, reference only)",
    "external_l02": "July survey plots, same years (trained on January survey)",
    "external_l02_forecast": "July survey plots, 2025-26 (trained on January survey to 2024)",
}
# Same-year baselines do not exist yet when forecasting.
SKIPPED = {(split, key) for split in ("forecast", "external_l02_forecast")
           for key in ("muni_year_mean", "same_year_neighbours")}

CANDIDATES = {
    "persistence": "Persistence (last year's change)",
    "damped_persistence": "Damped persistence (fitted AR(1))",
    "same_year_neighbours": "Nearest plots' same-year change",
    "muni_year_mean": "Municipality-year mean",
    "training_mean": "Training mean",
    "random_forest": "Random Forest",
    "random_forest_no_location": "Random Forest without location",
    "xgboost": "XGBoost",
}
LOCATION_FREE_COLS = [c for c in config.FEATURE_COLS if c not in config.LOCATION_COLS]
ML_MODELS = {
    "random_forest": ("random_forest", config.FEATURE_COLS),
    "random_forest_no_location": ("random_forest", LOCATION_FREE_COLS),
    "xgboost": ("xgboost", config.FEATURE_COLS),
}
# The forecast model Stage 4 explains is chosen among the full-feature models.
SELECTABLE = ("random_forest", "xgboost")
N_BOOTSTRAP = 1000


class FeatureModel:
    """Adapts an sklearn regressor to the fit(df, y) / predict(df) interface of the baselines."""

    def __init__(self, kind: str, features: list[str] = config.FEATURE_COLS):
        self.kind = kind
        self.features = features

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "FeatureModel":
        X = df[self.features]
        if self.kind == "xgboost":
            self.estimator_, self.params_ = gbm.build_and_tune(X, y, groups=df["plot_id"])
        else:
            self.estimator_ = RandomForestRegressor(**config.RF_PARAMS).fit(X, y)
            self.params_ = config.RF_PARAMS
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(df[self.features])


def _make_candidate(key: str):
    if key in ML_MODELS:
        return FeatureModel(*ML_MODELS[key])
    return baselines.build_baselines()[CANDIDATES[key]]


def mae_difference(y, pred, reference, groups, seed: int = config.RANDOM_STATE) -> dict:
    """
    MAE of `pred` minus MAE of `reference` (negative = better), with a 95%
    interval from resampling groups (sites) with replacement, so a site's
    several years stay together.
    """
    diff = np.abs(np.asarray(y) - pred) - np.abs(np.asarray(y) - reference)
    by_group = pd.DataFrame({"group": np.asarray(groups), "diff": diff}).groupby("group")["diff"].agg(["sum", "size"])
    sums, sizes = by_group["sum"].to_numpy(), by_group["size"].to_numpy()
    draws = np.random.default_rng(seed).integers(0, len(by_group), size=(N_BOOTSTRAP, len(by_group)))
    lo, hi = np.percentile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [2.5, 97.5])
    return {"mae_vs_persistence": float(diff.mean()), "mae_vs_persistence_lo": float(lo),
            "mae_vs_persistence_hi": float(hi)}


def _score(split: str, test: pd.DataFrame, preds: dict[str, np.ndarray]) -> list[dict]:
    """One comparison row per candidate, each against persistence on the same rows."""
    y = test[config.TARGET_COL]
    return [{"split": split, "split_label": SPLITS[split], "model_key": key, "model": CANDIDATES[key],
             **_metrics(y, pred), **mae_difference(y, pred, preds["persistence"], test["site_id"])}
            for key, pred in preds.items()]


def load_model_rows() -> pd.DataFrame:
    if not os.path.isfile(config.STAGE2_PATH):
        raise FileNotFoundError(f"Stage 2 output missing: {config.STAGE2_PATH}. Run stage 2 first.")
    df = pd.read_csv(config.STAGE2_PATH, encoding="utf-8-sig")
    missing = (set(config.FEATURE_COLS) | {config.TARGET_COL, "plot_id"}) - set(df.columns)
    if missing:
        raise ValueError(f"stage2.csv is missing columns: {missing}. Re-run stage 2.")
    # Model on post-announcement valuations only; pre-announcement years are
    # the baseline for the fab-impact analysis, not training data.
    df = df[df["post_announcement"] & df["prev_year_pct_change"].notna()].reset_index(drop=True)
    log.info("Model rows: %d (valuations %d-%d with a previous-year change).",
             len(df), df["valuation_year"].min(), df["valuation_year"].max())
    return df


def load_external_rows() -> pd.DataFrame:
    """L02 rows to test on: post-announcement, with a lag, excluding sites also valued by L01."""
    if not os.path.isfile(config.STAGE2_L02_PATH):
        raise FileNotFoundError(f"{config.STAGE2_L02_PATH} missing. Run stage 2 first.")
    df = pd.read_csv(config.STAGE2_L02_PATH, encoding="utf-8-sig")
    keep = df["post_announcement"] & df["prev_year_pct_change"].notna() & (df["site_id"] == df["plot_id"])
    return df[keep].reset_index(drop=True)


def external_test(l01: pd.DataFrame, l02: pd.DataFrame) -> tuple[list[dict], int]:
    """Fit every candidate on L01 rows and score it on L02 rows."""
    settings = {
        "external_l02": (l01.index == l01.index, l02.index == l02.index),
        "external_l02_forecast": ((l01["valuation_year"] <= config.FORECAST_TRAIN_MAX_YEAR).to_numpy(),
                                  (l02["valuation_year"] > config.FORECAST_TRAIN_MAX_YEAR).to_numpy()),
    }
    rows = []
    for split, (train_mask, test_mask) in settings.items():
        train, test = l01[train_mask], l02[test_mask]
        preds = {key: _make_candidate(key).fit(train, train[config.TARGET_COL]).predict(test)
                 for key in CANDIDATES if (split, key) not in SKIPPED}
        rows += _score(split, test, preds)
        log.info("  %s done.", SPLITS[split])
    return rows, len(l02)


def make_splits(df: pd.DataFrame) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    idx = np.arange(len(df))
    blocks = assign_spatial_blocks(df, n_blocks=N_BLOCKS)
    in_train_years = (df["valuation_year"] <= config.FORECAST_TRAIN_MAX_YEAR).to_numpy()
    return {
        "unseen_plots": list(GroupKFold(n_splits=N_FOLDS).split(idx, groups=df["plot_id"])),
        "unseen_areas": list(SpatialBlockKFold(n_splits=N_BLOCKS).split(idx, groups=blocks)),
        "forecast": [(idx[in_train_years], idx[~in_train_years])],
        "random_rows": list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE).split(idx)),
    }


def _metrics(y_true, y_pred) -> dict:
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": math.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "n": len(y_true),
    }


def evaluate_split(df: pd.DataFrame, folds, key: str) -> np.ndarray:
    """Out-of-fold predictions of one candidate (NaN for rows never in a test fold)."""
    y = df[config.TARGET_COL]
    pred = np.full(len(df), np.nan)
    for train_idx, test_idx in folds:
        model = _make_candidate(key).fit(df.iloc[train_idx], y.iloc[train_idx])
        pred[test_idx] = model.predict(df.iloc[test_idx])
    return pred


def run() -> pd.DataFrame:
    log.info("Training and comparing models.")
    df = load_model_rows()
    y = df[config.TARGET_COL]
    splits = make_splits(df)

    rows = []
    forecast_preds = {}
    for split, folds in splits.items():
        preds = {key: evaluate_split(df, folds, key) for key in CANDIDATES if (split, key) not in SKIPPED}
        scored = ~np.isnan(preds["persistence"])
        rows += _score(split, df[scored], {key: pred[scored] for key, pred in preds.items()})
        if split == "forecast":
            forecast_preds = preds
        log.info("  %s done.", SPLITS[split])

    external_rows, n_external = external_test(df, load_external_rows())
    rows += external_rows
    comparison = pd.DataFrame(rows)
    os.makedirs(config.ANALYSIS_DIR, exist_ok=True)
    comparison.to_csv(config.MODEL_COMPARISON_PATH, index=False)
    log.info("Wrote %s.", config.MODEL_COMPARISON_PATH)

    # Pick the better ML model on the forecast split and save it.
    forecast_r2 = comparison[comparison["split"] == "forecast"].set_index("model_key")["r2"]
    best = max(SELECTABLE, key=lambda k: forecast_r2[k])
    train_idx, test_idx = splits["forecast"][0]
    forecast_model = _make_candidate(best).fit(df.iloc[train_idx], y.iloc[train_idx])
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump(forecast_model.estimator_, config.FORECAST_MODEL_PATH)
    with open(config.BEST_MODEL_NAME_PATH, "w", encoding="utf-8") as fh:
        fh.write(CANDIDATES[best])

    test = df.iloc[test_idx][["point_id", "plot_id", "municipality", "valuation_year", "latitude",
                              "longitude", "distance_to_jasm_km", config.TARGET_COL]].copy()
    test = test.rename(columns={config.TARGET_COL: "actual"})
    for key, pred in forecast_preds.items():
        test[f"pred_{key}"] = pred[test_idx]
    test["predicted"] = test[f"pred_{best}"]
    test["residual"] = test["actual"] - test["predicted"]
    test.to_csv(config.FORECAST_PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    log.info("Saved %s (best on forecast split) and its forecast-split predictions.", CANDIDATES[best])

    for value, heading in (("r2", "R² by evaluation split"),
                           ("mae_vs_persistence", "MAE minus persistence's MAE (pp; negative = better)")):
        table = comparison.pivot(index="model", columns="split", values=value)[list(SPLITS)]
        print()
        print(f"  {heading}")
        print(table.reindex(list(CANDIDATES.values())).round(3).to_string(na_rep="n/a"))
    print()
    persistence = forecast_r2["persistence"]
    verdict = "beats" if forecast_r2[best] > persistence else "does NOT beat"
    print(f"  Forecast split: {CANDIDATES[best]} R²={forecast_r2[best]:.3f} {verdict} "
          f"persistence R²={persistence:.3f}.")
    print(f"  External tests use {n_external} July-survey rows not valued by the January survey.")

    from src import backtest   # imports this module
    backtest.run()
    return comparison


if __name__ == "__main__":
    run()
