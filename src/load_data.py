"""
Stage 1 — Load both MLIT land-price surveys.

Kumamoto (the study area):
  L01  Chika-Kouji, valued January 1  -> data/processed/stage1.csv
  L02  Prefectural survey, July 1     -> data/processed/stage1_l02.csv

Every Kyushu prefecture (Kumamoto plus the comparison prefectures, if
downloaded) -> data/processed/plot_prices.parquet, one row per plot and year
with the L01 2013-2018 history, which is all the fab-impact stage reads.

Every prefecture's computed changes are reconciled with MLIT's published
change rates; any mismatch stops the pipeline. Sites valued by both surveys
are paired by location (data/processed/common_sites.csv) and share a site_id,
so later analysis does not count one physical plot as two observations.
"""

import os
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from src import config
from src.data_sources import chika_kouji, land_price_survey, prefectural_survey
from src.logging_utils import get_logger

log = get_logger(__name__)

HISTORY_RELEASE_YEAR = 2021   # last L01 release before the announcement
HISTORY_FIRST_YEAR = 2013     # first L01 price year read from its history columns


def _mlit_round(past: int, current: int) -> float:
    """% change rounded to one decimal, halves away from zero (MLIT's convention)."""
    return float((Decimal(current - past) / Decimal(past) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def year_summary(frames: dict[int, pd.DataFrame], transitions: pd.DataFrame) -> pd.DataFrame:
    """Per-year check: records, share linked to the previous year, mismatches with MLIT's published rate."""
    rows = []
    for year, df in sorted(frames.items()):
        t = transitions[(transitions["valuation_year"] == year) & transitions["published_change_pct"].notna()]
        computed = [_mlit_round(p, c) for p, c in zip(t["past_year_price"], t["current_year_price"])]
        rows.append({
            "year": year,
            "records": len(df),
            "numbers_unique": df["number"].is_unique,
            "linked_share": df["linked"].mean() if year != min(frames) else float("nan"),
            "published_rates": len(t),
            "rate_mismatches": int(sum(c != p for c, p in zip(computed, t["published_change_pct"]))),
        })
    return pd.DataFrame(rows).set_index("year")


def _history_records(l01_frames: dict[int, pd.DataFrame], pref_code: str) -> pd.DataFrame:
    """L01 prices before 2019 from the 2021 release's history, with that plot's 2021 attributes."""
    history = chika_kouji.price_history(l01_frames, HISTORY_RELEASE_YEAR, HISTORY_FIRST_YEAR, pref_code)
    history = history[history["year"] < config.YEARS[0]]
    attrs = land_price_survey.price_records(
        chika_kouji.SURVEY.for_prefecture(pref_code), {HISTORY_RELEASE_YEAR: l01_frames[HISTORY_RELEASE_YEAR]}
    ).drop(columns=["year", "price", "source"]).set_index("plot_id")
    out = history.join(attrs, on="plot_id").assign(source="history")
    return out.reset_index()[land_price_survey.PRICE_COLUMNS]


def load_prefecture(pref_code: str) -> dict:
    """Load, validate and reconcile both surveys for one prefecture."""
    l01_frames = chika_kouji.load_years(pref_code)
    l02_frames = prefectural_survey.load_years(pref_code)
    l01 = chika_kouji.transitions(l01_frames, pref_code)
    l02 = prefectural_survey.transitions(l02_frames, pref_code)

    common = land_price_survey.match_common_sites(l01_frames, l02_frames).assign(pref_code=pref_code)
    site_ids = dict(zip(common["l02_plot_id"], common["l01_plot_id"]))
    l02["site_id"] = l02["plot_id"].map(site_ids).fillna(l02["plot_id"])

    summaries = {"L01": year_summary(l01_frames, l01), "L02": year_summary(l02_frames, l02)}
    for survey, summary in summaries.items():
        if summary["rate_mismatches"].sum():
            raise ValueError(f"{survey}/{pref_code}: computed changes disagree with MLIT's published rate.")

    prices = pd.concat([
        _history_records(l01_frames, pref_code),
        land_price_survey.price_records(chika_kouji.SURVEY.for_prefecture(pref_code), l01_frames),
        land_price_survey.price_records(prefectural_survey.SURVEY.for_prefecture(pref_code), l02_frames, site_ids),
    ], ignore_index=True)
    return {"L01": l01, "L02": l02, "common": common, "prices": prices, "summaries": summaries}


def _available(pref_code: str) -> bool:
    return os.path.isdir(os.path.join(config.CHIKA_KOUJI_RAW_DIR, f"L01-26_{pref_code}_GML"))


def run() -> dict[str, pd.DataFrame]:
    log.info("Loading MLIT land-price surveys.")
    kumamoto = load_prefecture(config.KUMAMOTO)
    controls = {}
    for pref in config.KYUSHU_CONTROL_PREFS:
        if _available(pref):
            controls[pref] = load_prefecture(pref)
        else:
            log.warning("No data for %s (%s); the Kyushu comparison group will be incomplete. "
                        "Run scripts/download_data.py.", config.PREF_NAMES[pref], pref)

    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    kumamoto["L01"].to_csv(config.STAGE1_PATH, index=False, encoding="utf-8-sig")
    kumamoto["L02"].to_csv(config.STAGE1_L02_PATH, index=False, encoding="utf-8-sig")
    loaded = [kumamoto, *controls.values()]
    common = pd.concat([p["common"] for p in loaded], ignore_index=True)
    common.to_csv(config.COMMON_SITES_PATH, index=False, encoding="utf-8-sig")
    prices = pd.concat([p["prices"] for p in loaded], ignore_index=True)
    prices.to_parquet(config.PLOT_PRICES_PATH, index=False)
    log.info("Wrote %s, %s, %s and %s.", config.STAGE1_PATH, config.STAGE1_L02_PATH,
             config.COMMON_SITES_PATH, config.PLOT_PRICES_PATH)

    for name, survey in (("L01 (January)", "L01"), ("L02 (July)", "L02")):
        t = kumamoto[survey]
        print()
        print(f"  Kumamoto {name}: {len(t)} transitions across {t['plot_id'].nunique()} plots")
        print(kumamoto["summaries"][survey].to_string(float_format=lambda v: f"{v:.3f}"))
    print()
    print("  Comparison prefectures (all reconciled with MLIT's published rates)")
    for pref, p in controls.items():
        checked = sum(int(s["published_rates"].sum()) for s in p["summaries"].values())
        print(f"    {config.PREF_NAMES[pref]:<10} L01 {len(p['L01']):>5} and L02 {len(p['L02']):>5} transitions, "
              f"{checked} published rates matched, {len(p['common'])} shared sites")
    print(f"  Price table: {len(prices):,} plot-years across {prices['pref_code'].nunique()} prefectures")
    return {"L01": kumamoto["L01"], "L02": kumamoto["L02"], "common_sites": common, "prices": prices}


if __name__ == "__main__":
    run()
