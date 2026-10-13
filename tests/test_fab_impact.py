"""
Checks on the fab-impact estimates against the real data.

The estimation engine (pyfixest, fixed effects absorbed) is compared with an
independent dummy-variable regression (statsmodels) on the January survey, so
a change of engine or options cannot silently change the published numbers.
"""

import pandas as pd
import pytest
import statsmodels.formula.api as smf

from src import config, fab_impact
from tests.conftest import requires_raw_data

pytestmark = requires_raw_data


@pytest.fixture(scope="module")
def panel():
    from src import load_data
    load_data.run()
    prices = fab_impact.load_prices()
    return fab_impact.build_panel(prices[prices["pref_code"] == config.KUMAMOTO])


def test_engine_matches_dummy_variable_regression(panel):
    d = panel[panel["survey"] == "L01"].copy()
    d["near_post"] = ((d["distance_to_jasm_km"] <= fab_impact.TREATMENT_RADIUS_KM) & d["post"]).astype(int)
    reference = smf.ols("pct_change ~ near_post + C(plot_id) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["site_id"])[0]})
    result = fab_impact.did_estimate(panel, survey="L01")
    assert result["estimate_pp"] == pytest.approx(reference.params["near_post"], abs=1e-8)
    se = (result["ci_high"] - result["ci_low"]) / (2 * 1.96)
    assert se == pytest.approx(reference.bse["near_post"], rel=0.01)
