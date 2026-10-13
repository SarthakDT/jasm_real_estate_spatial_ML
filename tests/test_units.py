"""
Unit tests on small synthetic inputs. They need no downloads, so they run on a
fresh clone and in CI.
"""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_sources import chika_kouji, land_price_survey as lps
from src.features import _add_target_and_lag
from src.models.baselines import GroupMean, Persistence, TrainingMean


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
