"""
Stage 4 — Forecast error analysis

Uses the forecast split from Stage 3 (trained on 2022-2024, predicting 2025
and 2026) to explain where the selected model goes wrong:

  - error by municipality and by year, next to the persistence baseline
  - permutation importance on the forecast years (how much R² drops when a
    feature is shuffled), which unlike impurity importance is measured on
    data the model did not train on. Distance to the fab, latitude and
    longitude carry overlapping information, so shuffling one alone
    understates them; they are shuffled together as one "location" group.
  - a location ablation: the same model refitted without the location group,
    scored on the same forecast years
  - Moran's I of the forecast residuals, to see whether errors cluster in space

Permutation importance describes what this model uses, not what drives land
prices, and a feature with negative importance made the forecasts worse.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from src import config, plot_style, spatial_diagnostics, train
from src.logging_utils import get_logger
from src.train import load_model_rows

N_REPEATS = 20
LOCATION_GROUP = "Location (distance to fab, latitude, longitude)"

log = get_logger(__name__)


FEATURE_LABELS = {
    "prev_year_pct_change": "Last year's % change",
    "distance_to_jasm_km": "Distance to fab (km)",
    "past_year_price": "Last year's price (¥/m²)",
    "lot_area_m2": "Lot area (m²)",
    "station_distance_m": "Distance to station (m)",
    "road_width_m": "Front road width (m)",
    "far": "Floor-area ratio (%)",
    "land_use_code": "Land use",
    "zoning_group": "Zoning",
    "planning_area_code": "Planning area",
    "flood_risk_class": "Flood risk class",
    "in_landslide_zone": "In landslide zone",
}


def _load_inputs():
    for path in (config.FORECAST_PREDICTIONS_PATH, config.FORECAST_MODEL_PATH):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} missing. Run stage 3 first.")
    preds = pd.read_csv(config.FORECAST_PREDICTIONS_PATH, encoding="utf-8-sig")
    model = joblib.load(config.FORECAST_MODEL_PATH)
    model_name = open(config.BEST_MODEL_NAME_PATH, encoding="utf-8").read().strip()
    return preds, model, model_name


def _error_tables(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    errors = preds.assign(
        model_abs_error=(preds["actual"] - preds["predicted"]).abs(),
        persistence_abs_error=(preds["actual"] - preds["pred_persistence"]).abs(),
    )
    cols = ["model_abs_error", "persistence_abs_error"]
    by_muni = errors.groupby("municipality")[cols].mean().assign(n=errors.groupby("municipality").size())
    by_year = errors.groupby("valuation_year")[cols].mean().assign(n=errors.groupby("valuation_year").size())
    return by_muni.sort_values("model_abs_error", ascending=False), by_year


def grouped_permutation_importance(model, X: pd.DataFrame, y: pd.Series, groups: dict[str, list[str]],
                                   seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Drop in R² when each group's columns are shuffled together (one row permutation per repeat)."""
    rng = np.random.default_rng(seed)
    base = r2_score(y, model.predict(X))
    rows = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(N_REPEATS):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(base - r2_score(y, model.predict(shuffled)))
        rows[name] = {"mean": np.mean(drops), "std": np.std(drops)}
    return pd.DataFrame.from_dict(rows, orient="index")


def location_ablation(model_name: str) -> pd.DataFrame:
    """Forecast-split scores of the chosen model with and without the location features."""
    df = load_model_rows()
    fit_rows = df[df["valuation_year"] <= config.FORECAST_TRAIN_MAX_YEAR]
    test = df[df["valuation_year"] > config.FORECAST_TRAIN_MAX_YEAR]
    kind = {name: key for key, name in train.CANDIDATES.items()}[model_name]
    rows = []
    for label, features in (("all features", config.FEATURE_COLS), ("without location", train.LOCATION_FREE_COLS)):
        pred = train.FeatureModel(kind, features).fit(fit_rows, fit_rows[config.TARGET_COL]).predict(test)
        rows.append({"model": model_name, "features": label, "r2": r2_score(test[config.TARGET_COL], pred),
                     "mae": mean_absolute_error(test[config.TARGET_COL], pred)})
    persistence = test["prev_year_pct_change"]
    rows.append({"model": train.CANDIDATES["persistence"], "features": "-",
                 "r2": r2_score(test[config.TARGET_COL], persistence),
                 "mae": mean_absolute_error(test[config.TARGET_COL], persistence)})
    return pd.DataFrame(rows)


def _plot_permutation_importance(model, model_name: str) -> pd.Series:
    df = load_model_rows()
    test = df[df["valuation_year"] > config.FORECAST_TRAIN_MAX_YEAR]
    groups = {FEATURE_LABELS.get(c, c): [c] for c in train.LOCATION_FREE_COLS}
    groups[LOCATION_GROUP] = config.LOCATION_COLS
    imp = grouped_permutation_importance(model, test[config.FEATURE_COLS], test[config.TARGET_COL], groups)
    imp = imp.sort_values("mean")
    imp.rename_axis("feature").sort_values("mean", ascending=False).to_csv(config.PERMUTATION_IMPORTANCE_PATH)

    fig, ax = plot_style.figure(8, 5.5)
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=plot_style.SERIES, height=0.6,
            error_kw={"ecolor": plot_style.TEXT_SECONDARY, "elinewidth": 1, "capsize": 2})
    ax.axvline(0, color=plot_style.TEXT_SECONDARY, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=plot_style.GRID, linewidth=0.8)
    ax.set_xlabel("Drop in forecast R² when the feature is shuffled")
    plot_style.title(ax, f"What the {model_name} forecast relies on",
                     f"Permutation importance on the {test['valuation_year'].min()}–{test['valuation_year'].max()} "
                     f"forecasts, ±1 sd over {N_REPEATS} shuffles; location features shuffled together")
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plot_style.save(fig, config.CHART_PATH)
    return imp["mean"].sort_values(ascending=False)


def run() -> pd.DataFrame:
    log.info("Analysing forecast errors.")
    preds, model, model_name = _load_inputs()


    by_muni, by_year = _error_tables(preds)
    importance = _plot_permutation_importance(model, model_name)
    ablation = location_ablation(model_name)
    ablation.to_csv(config.LOCATION_ABLATION_PATH, index=False)
    log.info("Wrote %s, %s and %s.", config.CHART_PATH, config.PERMUTATION_IMPORTANCE_PATH, config.LOCATION_ABLATION_PATH)

    diagnostics = spatial_diagnostics.run(residual_df=preds)

    print()
    print(f"  Model: {model_name}, forecast rows: {len(preds)}")
    print()
    print("  Mean absolute error by year (pp)")
    print(by_year.round(2).to_string())
    print()
    print("  Municipalities with the largest model errors (pp)")
    print(by_muni.head(8).round(2).to_string())
    print()
    print("  Permutation importance (drop in R²)")
    print(importance.round(3).to_string())
    print()
    print("  Location ablation on the forecast years")
    print(ablation.round(3).to_string(index=False))
    print()
    obs, res = diagnostics["observed_change"], diagnostics["forecast_residuals"]
    print(f"  Moran's I, observed change (mean over years): {obs['mean_morans_i']:.3f}")
    print(f"  Moran's I, forecast residuals (mean over years): {res['mean_morans_i']:.3f} "
          f"(max p={res['max_p_value']:.3f})")
    return preds


if __name__ == "__main__":
    run()
