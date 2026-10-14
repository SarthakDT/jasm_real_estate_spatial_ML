"""
End-to-end smoke test for the pipeline.

Not a substitute for unit tests on individual transforms: this runs the real
pipeline on the raw data and checks that each stage produces what the next
one expects.
"""

import json
import os

import joblib
import pandas as pd

from src import config, evaluate, fab_impact, fab_inference, features, load_data, train
from tests.conftest import requires_raw_data


@requires_raw_data
def test_pipeline_end_to_end():
    load_data.run()
    stage1 = pd.read_csv(config.STAGE1_PATH, encoding="utf-8-sig")
    assert len(stage1) > 0
    assert stage1["valuation_year"].min() == config.YEARS[0] + 1
    assert stage1["point_id"].is_unique
    stage1_l02 = pd.read_csv(config.STAGE1_L02_PATH, encoding="utf-8-sig")
    assert stage1_l02["point_id"].is_unique
    assert stage1_l02["plot_id"].str.startswith("L02:").all()
    assert (stage1_l02["site_id"] != stage1_l02["plot_id"]).any(), "expected sites shared with L01"

    features.run()
    stage2 = pd.read_csv(config.STAGE2_PATH, encoding="utf-8-sig")
    for col in config.FEATURE_COLS + [config.TARGET_COL]:
        assert col in stage2.columns
    assert "spatial_decay" not in stage2.columns
    assert (stage2["municipality"] == "Kikuyo-cho").any(), (
        "Kikuyo-cho (the JASM fab host municipality, code 43404) should be present."
    )

    comparison = train.run()
    expected = {(split, key) for split in train.SPLITS for key in train.CANDIDATES} - train.SKIPPED
    assert set(zip(comparison["split"], comparison["model_key"])) == expected
    assert comparison["r2"].notna().all()
    assert (comparison["mae_vs_persistence_lo"] <= comparison["mae_vs_persistence_hi"]).all()
    backtest = pd.read_csv(config.BACKTEST_PATH)
    assert set(backtest["survey"]) == {"L01", "L02"}
    assert backtest.loc[backtest["scope"] == "origin", "target_year"].max() == config.YEARS[-1]
    assert os.path.isfile(config.BACKTEST_FIGURE)
    model = joblib.load(config.FORECAST_MODEL_PATH)
    assert hasattr(model, "predict")
    preds = pd.read_csv(config.FORECAST_PREDICTIONS_PATH, encoding="utf-8-sig")
    assert set(preds["valuation_year"]) == {y for y in config.YEARS if y > config.FORECAST_TRAIN_MAX_YEAR}

    evaluate.run()
    assert os.path.isfile(config.CHART_PATH)
    importance = pd.read_csv(config.PERMUTATION_IMPORTANCE_PATH)
    assert evaluate.LOCATION_GROUP in set(importance["feature"])
    assert len(pd.read_csv(config.LOCATION_ABLATION_PATH)) == 3
    diagnostics = json.load(open(config.SPATIAL_DIAGNOSTICS_PATH, encoding="utf-8"))
    # Observed changes must be spatially autocorrelated: that is why the
    # comparison includes a spatial-block split.
    assert diagnostics["observed_change"]["mean_morans_i"] > 0
    assert diagnostics["observed_change"]["max_p_value"] < 0.05

    results = fab_impact.run()
    primary = results["summary"]["primary"]
    assert primary["control"] == "kyushu" and primary["n_comparison_sites"] > 100
    assert primary["ci_low"] <= primary["estimate_pp"] <= primary["ci_high"]
    assert results["headline_range"]["low"] <= primary["estimate_pp"] <= results["headline_range"]["high"]
    for spec in results["event_studies"].values():
        assert fab_impact.REFERENCE_YEAR in [row["year"] for row in spec["coefficients"]]
        assert 0 <= spec["pretrend"]["p_value"] <= 1
    for test in results["inference"]["placebo"]:
        assert test["n_placebos"] >= 100 and 0 < test["p_value"] <= 1
    assert results["inference"]["municipality_clustered"]["primary"]["n_treated_clusters"] > 0
    for path in (fab_impact.BANDS_FIGURE, fab_impact.EVENT_STUDY_FIGURE, fab_impact.MAP_FIGURE,
                 fab_inference.PLACEBO_FIGURE):
        assert os.path.isfile(path)
