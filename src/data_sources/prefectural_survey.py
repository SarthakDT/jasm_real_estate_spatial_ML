"""
MLIT prefectural land price survey (都道府県地価調査), Kyushu prefectures.

Valued July 1 by the prefecture, 2015-2026 releases (MLIT publishes no 2014
file; 2015-2017 are shapefile-only). In Kumamoto about 470 plots a year, roughly twice
L01, so it adds plots near the fab and a mid-year reading six months after
each L01 valuation. Forest plots (land-use code 020) are excluded.

Its records also carry a price history, but the "selected year" flags that
show whether the site was a benchmark in each year are truncated in these
files, so the history is not used: the pre-announcement period comes from
the linked yearly files instead.
"""

import pandas as pd

from src import config
from src.data_sources import land_price_survey as lps

SURVEY = lps.Survey(
    code="L02",
    name="Prefectural survey (July 1)",
    raw_dir=config.PREFECTURAL_SURVEY_RAW_DIR,
    years=config.L02_YEARS,
    schemas=config._L02_SCHEMA,
    valuation_month=7,
    id_prefix="L02:",
    excluded_use_codes=config.L02_EXCLUDED_USE_CODES,
)


def load_years(pref_code: str = config.KUMAMOTO) -> dict[int, pd.DataFrame]:
    """All raw years for a prefecture, parsed and with plot_ids assigned."""
    return lps.load_years(SURVEY.for_prefecture(pref_code))


def transitions(frames: dict[int, pd.DataFrame] | None = None, pref_code: str = config.KUMAMOTO) -> pd.DataFrame:
    """Validated year-over-year transitions."""
    survey = SURVEY.for_prefecture(pref_code)
    frames = frames if frames is not None else load_years(pref_code)
    return lps.validate(survey, lps.build_transitions(survey, frames))
