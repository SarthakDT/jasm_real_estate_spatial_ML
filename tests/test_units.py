"""
Unit tests on small synthetic inputs. They need no downloads, so they run on a
fresh clone and in CI.
"""

import numpy as np
import pandas as pd
import pytest

from src import config, train
from src.data_sources import chika_kouji, land_price_survey as lps
from src.features import _add_target_and_lag
from src.models.baselines import DampedPersistence, GroupMean, Persistence, SameYearNeighbours, TrainingMean


def _year(year: int, records: list[tuple]) -> pd.DataFrame:
    """A minimal parsed year: (number, prev_number, price, site_status) per record."""
    rows = []
    for number, prev_number, price, status in records:
        muni, use, serial = number.split("-")
        rows.append({
            "number": number, "prev_number": prev_number, "price": price, "year": year,
            "site_status": status, "muni_code": muni, "use_code": use, "serial": serial,
            "latitude": 32.87, "longitude": 130.80, "published_change_pct": np.nan,
            "current_use": "住宅", "lot_area_m2": 200.0, "road_width_m": 6.0, "station_name": "x",
            "station_distance_m": 1000.0, "zoning": "1中専", "planning_area": "市街化", "bcr": 60.0, "far": 200.0,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def frames():
    """
    43404-000-001: continuing plot, price 100 -> 110 -> 121.
    43404-000-002: renumbered to 43404-000-009 in 2021 (previous number still points at 002).
    43404-000-003: replaced in 2021 by a new site that reuses number 003 (blank previous number).
    """
    return lps.assign_plot_ids({
        2019: _year(2019, [("43404-000-001", "43404-000-001", 100, "1"),
                           ("43404-000-002", "43404-000-002", 200, "1"),
                           ("43404-000-003", "43404-000-003", 300, "1")]),
        2020: _year(2020, [("43404-000-001", "43404-000-001", 110, "1"),
                           ("43404-000-002", "43404-000-002", 220, "1"),
                           ("43404-000-003", "43404-000-003", 330, "1")]),
        2021: _year(2021, [("43404-000-001", "43404-000-001", 121, "1"),
                           ("43404-000-009", "43404-000-002", 242, "2"),
                           ("43404-000-003", "43404-000-000", 500, "4")]),
    })


def test_continuing_and_renumbered_plots_keep_their_history(frames):
    ids = {y: dict(zip(f["number"], f["plot_id"])) for y, f in frames.items()}
    assert ids[2019]["43404-000-001"] == ids[2021]["43404-000-001"] == "43404-000-001/2019"
    assert ids[2021]["43404-000-009"] == ids[2019]["43404-000-002"]


def test_replaced_site_with_reused_number_starts_a_new_history(frames):
    new_site = frames[2021].set_index("number").loc["43404-000-003"]
    assert not new_site["linked"]
    assert new_site["plot_id"] == "43404-000-003/2021"


def test_transitions_and_lag(frames):
    t = lps.build_transitions(chika_kouji.SURVEY, frames)
    # 2020: all three plots link to 2019. 2021: the continuing and renumbered
    # plots link; the replaced site does not.
    assert len(t) == 3 + 2
    assert set(t.loc[t["valuation_year"] == 2021, "plot_id"]) == {"43404-000-001/2019", "43404-000-002/2019"}
    t = _add_target_and_lag(t)
    plot1 = t[t["plot_id"] == "43404-000-001/2019"].set_index("valuation_year")
    assert plot1.loc[2020, config.TARGET_COL] == pytest.approx(10.0)
    assert plot1.loc[2021, "prev_year_pct_change"] == pytest.approx(10.0)
    assert np.isnan(plot1.loc[2020, "prev_year_pct_change"])


def test_validate_rejects_a_linked_replaced_site(frames):
    t = lps.build_transitions(chika_kouji.SURVEY, frames)
    t.loc[t.index[0], "site_status"] = "4"
    with pytest.raises(ValueError, match="replaced-site status"):
        lps.validate(chika_kouji.SURVEY, t)


def test_baselines():
    df = pd.DataFrame({"prev_year_pct_change": [1.0, 2.0, 3.0],
                       "municipality": ["a", "a", "b"], "valuation_year": [2022, 2022, 2022]})
    y = pd.Series([2.0, 4.0, 9.0])
    assert Persistence().fit(df, y).predict(df).tolist() == [1.0, 2.0, 3.0]
    assert TrainingMean().fit(df, y).predict(df).tolist() == [5.0, 5.0, 5.0]
    unseen = pd.DataFrame({"municipality": ["a", "c"], "valuation_year": [2022, 2022]})
    assert GroupMean(["municipality", "valuation_year"]).fit(df, y).predict(unseen).tolist() == [3.0, 5.0]
    damped = DampedPersistence().fit(df, pd.Series([1.0, 3.0, 5.0]))   # y = 2 * lag - 1
    assert np.allclose(damped.predict(df), [1.0, 3.0, 5.0])


def test_same_year_neighbours_uses_only_that_year():
    train_rows = pd.DataFrame({"latitude": [32.80, 32.80, 33.50], "longitude": [130.70, 130.71, 130.70],
                               "valuation_year": [2022, 2022, 2023]})
    model = SameYearNeighbours(k=2).fit(train_rows, pd.Series([1.0, 3.0, 50.0]))
    test_rows = pd.DataFrame({"latitude": [32.81, 32.81], "longitude": [130.70, 130.70],
                              "valuation_year": [2022, 2024]})
    pred = model.predict(test_rows)
    assert pred[0] == 2.0 and np.isnan(pred[1])   # 2023's far plot is never used; 2024 has no training rows


def test_mae_difference_interval():
    y = np.zeros(200)
    reference = np.ones(200)
    groups = np.repeat(np.arange(50), 4)
    out = train.mae_difference(y, np.full(200, 0.5), reference, groups)
    assert out["mae_vs_persistence"] == -0.5 and out["mae_vs_persistence_lo"] == out["mae_vs_persistence_hi"] == -0.5
    noisy = np.random.default_rng(0).normal(0, 1, 200)
    out = train.mae_difference(y, noisy, reference, groups)
    assert out["mae_vs_persistence_lo"] < out["mae_vs_persistence"] < out["mae_vs_persistence_hi"]


def synthetic_panel(effect: float = 3.0, dip: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """
    A panel shaped like the real one: 300 sites, 60 Kumamoto plots within 10 km
    of the fab (and 5 km from the earthquake epicentre), 240 comparison plots,
    one survey, 2014-2026. Near plots get `effect` extra growth from 2022 and,
    if `dip` is set, run `dip` behind in 2017-2020 (the post-earthquake years).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(300):
        near = i < 60
        trend = rng.normal(0, 1)
        for year in range(2014, 2027):
            y = trend + 0.3 * (year - 2014) + rng.normal(0, 0.5)
            if near and year >= 2022:
                y += effect
            if near and 2017 <= year <= 2020:
                y -= dip
            rows.append({"survey": "L01", "plot_id": f"p{i}", "site_id": f"p{i}", "year": year, "pct_change": y,
                         "distance_to_jasm_km": 5.0 if near else 50.0, "distance_to_epicentre_km": 5.0 if near else 200.0,
                         "post": year >= 2022, "quake_period": 2017 <= year <= 2020, "survey_year": f"L01_{year}",
                         "kumamoto": near, "control_eligible": not near, "muni_code": "x", "municipality": "x"})
    return pd.DataFrame(rows)


def test_did_recovers_a_planted_effect():
    from src.fab_impact import did_estimate
    result = did_estimate(synthetic_panel(effect=3.0))
    assert result["estimate_pp"] == pytest.approx(3.0, abs=0.15)
    assert result["ci_low"] < 3.0 < result["ci_high"]


def test_earthquake_dip_inflates_the_all_years_baseline_and_the_adjustment_removes_it():
    """
    The audit's finding as a regression test: a temporary pre-period dip near the
    fab inflates the estimate when every pre-year is the baseline, and the
    earthquake adjustment or the pre-earthquake baseline recovers the true effect.
    """
    from src.fab_impact import did_estimate
    panel = synthetic_panel(effect=3.0, dip=1.0)
    inflated = did_estimate(panel, quake_control=False)["estimate_pp"]
    assert inflated == pytest.approx(3.0 + 1.0 * 4 / 8, abs=0.15)  # 4 of the 8 pre-years are dip years
    assert did_estimate(panel)["estimate_pp"] == pytest.approx(3.0, abs=0.15)
    assert did_estimate(panel, baseline="excl_quake")["estimate_pp"] == pytest.approx(3.0, abs=0.15)


def test_event_study_recovers_the_planted_path():
    from src.fab_impact import event_study
    rows = event_study(synthetic_panel(effect=3.0))["coefficients"]
    es = pd.DataFrame(rows).set_index("year")["estimate_pp"]
    assert es.loc[2022:].mean() == pytest.approx(3.0, abs=0.2)
    assert es.loc[:2020].abs().max() < 0.3
