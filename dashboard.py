"""
Dashboard for the JASM land-price analysis.

Run the pipeline first (`python main.py --all`), then:
    streamlit run dashboard.py
"""

import json
import os

import altair as alt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, fab_impact, plot_style, train

st.set_page_config(page_title="TSMC fab and Kumamoto land prices", page_icon=":material/factory:", layout="wide")

REQUIRED = [fab_impact.PANEL_PATH, fab_impact.DISTANCE_BANDS_PATH, fab_impact.COMPARISON_GROUPS_PATH,
            fab_impact.DID_RESULTS_PATH, fab_impact.CUMULATIVE_PATH, config.MODEL_COMPARISON_PATH,
            config.BACKTEST_PATH, config.FORECAST_PREDICTIONS_PATH]
FIRST, LAST = fab_impact.HISTORY_RELEASE_YEAR, max(config.YEARS[-1], config.L02_YEARS[-1])
ANNOUNCE_X = config.FIRST_POST_VALUATION_YEAR - 0.5
SURVEYS = {"L01": "January survey (Chika-Kouji)", "L02": "July survey (prefectural)"}
KYUSHU_LINE = "Kyushu comparison plots"
# Per comparison group: (summary-spec prefix, ring specs, event-study specs).
CONTROLS = {
    "kyushu": ("Similar land elsewhere in Kyushu", ("primary", "kyushu_excl_quake"),
               ("primary", "primary_l01", "primary_l02")),
    "kumamoto": ("Rest of Kumamoto (original design)", ("kumamoto_adjusted", "kumamoto_unadjusted"), ("kumamoto",)),
}


@st.cache_data
def load_outputs():
    panel = pd.read_csv(fab_impact.PANEL_PATH, encoding="utf-8-sig")
    bands = pd.read_csv(fab_impact.DISTANCE_BANDS_PATH, encoding="utf-8-sig")
    groups = pd.read_csv(fab_impact.COMPARISON_GROUPS_PATH, encoding="utf-8-sig")
    with open(fab_impact.DID_RESULTS_PATH, encoding="utf-8") as fh:
        did = json.load(fh)
    comparison = pd.read_csv(config.MODEL_COMPARISON_PATH)
    backtest = pd.read_csv(config.BACKTEST_PATH)
    forecast = pd.read_csv(config.FORECAST_PREDICTIONS_PATH, encoding="utf-8-sig")
    best_name = open(config.BEST_MODEL_NAME_PATH, encoding="utf-8").read().strip()
    cum = pd.read_csv(fab_impact.CUMULATIVE_PATH, encoding="utf-8-sig")
    cum = cum[cum["pref_code"] == int(config.KUMAMOTO)]
    return panel, bands, groups, did, comparison, backtest, forecast, best_name, cum


def event_rules(top: float, survey: str = "L01") -> alt.Chart:
    """Earthquake and announcement markers. The July survey's 2016 valuation already followed the earthquakes."""
    quake_x = fab_impact.EARTHQUAKE_FIRST_VALUATION[survey] - 0.5
    events = pd.DataFrame({"x": [quake_x, ANNOUNCE_X], "label": ["Kumamoto earthquakes", "Fab announced"], "y": [top, top]})
    rules = alt.Chart(events).mark_rule(strokeDash=[4, 4], color=plot_style.TEXT_SECONDARY).encode(x="x:Q")
    text = alt.Chart(events).mark_text(align="left", dx=4, dy=8, fontSize=11, color=plot_style.TEXT_SECONDARY).encode(
        x="x:Q", y=alt.Y("y:Q"), text="label:N")
    return rules + text


def year_axis():
    return alt.X("year:Q", title=None, axis=alt.Axis(format="d", tickMinStep=1))


if not all(os.path.isfile(p) for p in REQUIRED):
    st.error("Pipeline outputs are missing. Run `python scripts/download_data.py` and then `python main.py --all`.")
    st.stop()

panel, bands, groups, did, comparison, backtest, forecast, best_name, cum = load_outputs()
summary, rings, studies, inference = did["summary"], did["rings"], did["event_studies"], did["inference"]
radius = did["treatment_radius_km"]
head = did["headline_range"]
placebos = {t["radius_km"]: t for t in inference["placebo"]}
mae_gap = comparison.set_index(["split", "model_key"])["mae_vs_persistence"]
latest_l02 = bands[(bands["survey"] == "L02") & (bands["band"] == fab_impact.BANDS[0][2])].set_index("year")["mean_pct_change"]
latest_year = int(latest_l02.index.max())

st.title("Did TSMC's Kumamoto fab move land prices?")
st.caption(
    "MLIT benchmark land prices from two official surveys: Chika-Kouji (valued January 1) and the prefectural "
    "survey (valued July 1), for Kumamoto and, as a comparison, the rest of Kyushu. TSMC announced the JASM fab in "
    "Kikuyo in October 2021; the 2022 valuation is the first after it in both. Estimates are associations timed "
    "with the announcement, and cover everything that arrived with the fab."
)

with st.container(horizontal=True):
    st.metric("Extra annual growth within 5 km", f"{summary['kyushu_5km']['estimate_pp']:+.1f} pp",
              f"placebo p = {placebos[5]['p_value']:.3f}", delta_color="off", border=True,
              help="Against similar land elsewhere in Kyushu. The placebo p-value is the share of "
                   f"{placebos[5]['n_placebos']} placebo sites in other prefectures with an estimate as large.")
    st.metric(f"Within {radius} km, range across comparisons", f"+{head['low']:.1f} to +{head['high']:.1f} pp",
              f"placebo p = {placebos[radius]['p_value']:.3f}", delta_color="off", border=True,
              help="Both comparison groups, with the earthquake years handled two ways.")
    st.metric(f"Within {radius} km: January / July survey",
              f"{summary['kyushu_l01']['estimate_pp']:+.1f} / {summary['kyushu_l02']['estimate_pp']:+.1f} pp",
              "two surveys, about 25 sites shared", delta_color="off", border=True)
    st.metric(f"Latest reading: July {latest_year}, within 5 km", f"{latest_l02[latest_year]:+.1f}%",
              f"July {latest_year - 1}: {latest_l02[latest_year - 1]:+.1f}%", delta_color="off", border=True,
              help="Mean annual change of July-survey plots within 5 km of the fab.")
    best_key = {v: k for k, v in train.CANDIDATES.items()}[best_name]
    st.metric(f"Forecast error, {best_name} vs persistence", f"{mae_gap[('forecast', best_key)]:+.2f} pp MAE",
              "positive = worse than persistence", delta_color="off", border=True)

tab_impact, tab_models, tab_errors, tab_data = st.tabs(
    [":material/factory: Fab impact", ":material/leaderboard: Model evaluation",
     ":material/error: Forecast errors", ":material/table: Data"]
)

# ── Fab impact ────────────────────────────────────────────────────────────────
with tab_impact:
    band_order = [b[2] for b in fab_impact.BANDS] + [KYUSHU_LINE]
    with st.container(horizontal=True):
        survey = st.segmented_control("Survey", list(SURVEYS), default="L02", format_func=lambda s: SURVEYS[s],
                                      key="survey") or "L02"
        control = st.segmented_control("Comparison group", list(CONTROLS), default="kyushu",
                                       format_func=lambda c: CONTROLS[c][0], key="control") or "kyushu"
    control_label, ring_keys, study_keys = CONTROLS[control]
    survey_bands = pd.concat([
        bands[bands["survey"] == survey],
        groups[(groups["survey"] == survey) & (groups["group"] == KYUSHU_LINE)].rename(columns={"group": "band"}),
    ])
    survey_cum = cum[cum["survey"] == survey]
    near = survey_cum["distance_to_jasm_km"] <= radius
    with st.container(border=True):
        st.subheader(f"Mean annual price change by distance from the fab, {SURVEYS[survey].lower()}")
        st.caption(f"Median change {FIRST}–{LAST}: {survey_cum.loc[near, 'cum_change'].median():+.0f}% for "
                   f"{near.sum()} Kumamoto plots within {radius} km, {survey_cum.loc[~near, 'cum_change'].median():+.0f}% "
                   f"for {(~near).sum()} farther away. The grey line is similar land elsewhere in Kyushu.")
        top = float(survey_bands["mean_pct_change"].max())
        lines = alt.Chart(survey_bands).mark_line(point=True, strokeWidth=2).encode(
            x=year_axis(),
            y=alt.Y("mean_pct_change:Q", title="Mean annual change (%)"),
            color=alt.Color("band:N", title="Distance from fab", sort=band_order,
                            scale=alt.Scale(domain=band_order,
                                            range=plot_style.DISTANCE_RAMP + [plot_style.TEXT_SECONDARY])),
            tooltip=[alt.Tooltip("band:N", title="Group"), alt.Tooltip("year:Q", format="d"),
                     alt.Tooltip("mean_pct_change:Q", title="Mean change (%)", format=".1f"),
                     alt.Tooltip("n_plots:Q", title="Plots")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=plot_style.TEXT_SECONDARY).encode(y="y:Q")
        st.altair_chart(zero + lines + event_rules(top, survey), width="stretch")

    col_rings, col_table = st.columns([2, 3])
    with col_rings:
        with st.container(border=True):
            st.subheader("Extra annual growth by distance")
            st.caption(f"Against {control_label.lower()}, after 2021, 95% CI clustered by site.")
            ring_df = pd.concat([pd.DataFrame(rings[k]["rings"]).assign(spec=rings[k]["label"]) for k in ring_keys])
            st.dataframe(
                ring_df.pivot(index="ring", columns="spec", values="estimate_pp").round(2),
                width="stretch", column_config={c: st.column_config.NumberColumn(format="%+.2f pp")
                                                for c in ring_df["spec"].unique()})
    with col_table:
        with st.container(border=True):
            st.subheader(f"Difference-in-differences, within {radius} km")
            st.caption("Every specification against this comparison group, fixed before results were seen.")
            specs = pd.DataFrame([s for s in summary.values() if s["control"] == control])[
                ["label", "estimate_pp", "ci_low", "ci_high", "n_near_sites", "n_comparison_sites"]]
            st.dataframe(
                specs, hide_index=True, width="stretch",
                column_config={
                    "label": st.column_config.TextColumn("Specification", width="large"),
                    "estimate_pp": st.column_config.NumberColumn("Estimate (pp)", format="%+.2f"),
                    "ci_low": st.column_config.NumberColumn("CI low", format="%+.2f"),
                    "ci_high": st.column_config.NumberColumn("CI high", format="%+.2f"),
                    "n_near_sites": st.column_config.NumberColumn("Near sites"),
                    "n_comparison_sites": st.column_config.NumberColumn("Comparison sites"),
                },
            )

    with st.container(border=True):
        st.subheader(f"Event study: plots within {radius} km vs {control_label.lower()}")
        st.caption(f"Extra annual price change relative to {fab_impact.REFERENCE_YEAR} (zero by construction), with "
                   "95% confidence intervals and the joint test that all pre-announcement gaps are zero.")
        offsets = dict(zip(study_keys, [-0.2, 0.0, 0.2]))
        es = pd.concat([pd.DataFrame(studies[k]["coefficients"]).assign(sample=studies[k]["label"]) for k in study_keys])
        es["year_shift"] = es["year"] + es["sample"].map({studies[k]["label"]: dx for k, dx in offsets.items()})
        names = [studies[k]["label"] for k in study_keys]
        color = alt.Color("sample:N", title=None, sort=names,
                          scale=alt.Scale(domain=names, range=plot_style.CATEGORICAL[:len(names)]))
        base = alt.Chart(es).encode(x=alt.X("year_shift:Q", title=None, axis=alt.Axis(format="d", tickMinStep=1)),
                                    color=color)
        bars = base.mark_rule(strokeWidth=2).encode(y=alt.Y("ci_low:Q", title="Extra annual change (pp)"), y2="ci_high:Q")
        dots = base.mark_circle(size=70, opacity=1).encode(
            y="estimate_pp:Q",
            tooltip=[alt.Tooltip("sample:N"), alt.Tooltip("year:Q", format="d"),
                     alt.Tooltip("estimate_pp:Q", title="Estimate (pp)", format="+.2f"),
                     alt.Tooltip("ci_low:Q", title="95% CI low", format="+.2f"),
                     alt.Tooltip("ci_high:Q", title="95% CI high", format="+.2f")],
        )
        st.altair_chart(zero + bars + dots + event_rules(float(es["ci_high"].max())), width="stretch")
        st.caption(" · ".join(f"{studies[k]['label']}: pre-trend p = {studies[k]['pretrend']['p_value']:.3g}"
                              for k in study_keys))

    with st.container(border=True):
        st.subheader("Placebo fabs elsewhere in Kyushu")
        st.caption(f"The same estimate around {placebos[radius]['n_placebos']} placebo sites in the other Kyushu "
                   "prefectures, against the real fab (line). Spatially correlated prices make large placebo "
                   "estimates common; the real one is convincing only if it stands out.")
        cols = st.columns(len(placebos))
        for col, (km, t) in zip(cols, sorted(placebos.items())):
            hist = alt.Chart(pd.DataFrame({"estimate": t["estimates"]})).mark_bar(color=plot_style.DISTANCE_RAMP[4]).encode(
                x=alt.X("estimate:Q", bin=alt.Bin(maxbins=30), title="Placebo estimate (pp)"),
                y=alt.Y("count():Q", title="Placebo sites"))
            real = alt.Chart(pd.DataFrame({"x": [t["real_estimate_pp"]]})).mark_rule(
                color=plot_style.DISTANCE_RAMP[0], strokeWidth=2).encode(x="x:Q")
            with col:
                st.markdown(f"**Within {km} km:** fab {t['real_estimate_pp']:+.1f} pp, p = {t['p_value']:.3f}")
                st.altair_chart(hist + real, width="stretch")

    with st.container(border=True):
        st.subheader(f"Price change {FIRST}–{LAST}, {SURVEYS[survey].lower()}")
        fig = px.scatter_map(
            survey_cum, lat="latitude", lon="longitude", color="cum_change", hover_name="municipality",
            hover_data={"cum_change": ":.1f", "distance_to_jasm_km": ":.1f", "latitude": False, "longitude": False},
            labels={"cum_change": "Change (%)", "distance_to_jasm_km": "Distance to fab (km)"},
            color_continuous_scale=[plot_style.NEGATIVE, plot_style.NEUTRAL, plot_style.SERIES, plot_style.DISTANCE_RAMP[0]],
            color_continuous_midpoint=0, zoom=8, height=520, map_style="carto-positron",
        )
        fig.add_trace(go.Scattermap(lat=[config.JASM_COORDINATES[0]], lon=[config.JASM_COORDINATES[1]],
                                    mode="markers+text", marker={"size": 14, "color": "black"},
                                    text=["JASM fab"], textposition="top right", name="JASM fab", showlegend=False))
        fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
        st.plotly_chart(fig, width="stretch")

# ── Model evaluation ─────────────────────────────────────────────────────────
with tab_models:
    st.markdown(
        "Every candidate is scored on the same splits. The random-row split is shown for reference only: a plot's "
        "other years sit in training, so it does not test generalisation to new plots. \"MAE vs persistence\" is "
        "each model's mean absolute error minus that of the rule \"same as last year\" (negative = better)."
    )
    metrics = {"mae_vs_persistence": "MAE vs persistence (pp)", "r2": "R²", "mae": "MAE (pp)", "rmse": "RMSE (pp)"}
    metric = st.segmented_control("Metric", list(metrics), default="mae_vs_persistence", format_func=metrics.get)
    table = comparison.pivot(index="model", columns="split_label", values=metric or "mae_vs_persistence")
    table = table.reindex(index=list(train.CANDIDATES.values()), columns=list(train.SPLITS.values()))
    st.dataframe(table, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in table.columns})
    st.caption("Same-year baselines (municipality-year mean, nearest plots) are not available for the forecast "
               "splits: same-year values do not exist yet when forecasting. Intervals for the MAE differences are "
               "in data/analysis/model_comparison.csv.")

    with st.container(border=True):
        st.subheader("Rolling-origin backtest")
        st.caption("Train on all years up to each origin, predict the next year, in each survey.")
        pooled = backtest[backtest["scope"] == "pooled"].pivot(index="model", columns="survey", values="mae_vs_persistence")
        st.dataframe(pooled, width="stretch",
                     column_config={c: st.column_config.NumberColumn(f"{c}: MAE vs persistence", format="%+.3f")
                                    for c in pooled.columns})
        st.image(config.BACKTEST_FIGURE)

    with st.container(border=True):
        st.subheader("What the forecast model uses")
        st.image(config.CHART_PATH)

# ── Forecast errors ──────────────────────────────────────────────────────────
with tab_errors:
    forecast["abs_error"] = forecast["residual"].abs()
    forecast["persistence_abs_error"] = (forecast["actual"] - forecast["pred_persistence"]).abs()
    year = st.segmented_control("Valuation year", sorted(forecast["valuation_year"].unique()),
                                default=int(forecast["valuation_year"].max()), format_func=str)
    view = forecast if year is None else forecast[forecast["valuation_year"] == year]

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.subheader(f"Actual vs predicted ({best_name})")
            lo, hi = float(min(view["actual"].min(), view["predicted"].min())), float(max(view["actual"].max(), view["predicted"].max()))
            diag = alt.Chart(pd.DataFrame({"x": [lo, hi]})).mark_line(strokeDash=[4, 4], color=plot_style.TEXT_SECONDARY).encode(x="x:Q", y="x:Q")
            pts = alt.Chart(view).mark_circle(size=40, color=plot_style.SERIES, opacity=0.7).encode(
                x=alt.X("actual:Q", title="Actual change (%)"), y=alt.Y("predicted:Q", title="Predicted change (%)"),
                tooltip=["municipality", alt.Tooltip("actual:Q", format=".1f"), alt.Tooltip("predicted:Q", format=".1f"),
                         alt.Tooltip("pred_persistence:Q", title="Persistence", format=".1f")])
            st.altair_chart(diag + pts, width="stretch")
    with col_b:
        with st.container(border=True):
            st.subheader("Where the errors are")
            fig = px.scatter_map(view, lat="latitude", lon="longitude", color="abs_error", size="abs_error",
                                 hover_name="municipality", color_continuous_scale=plot_style.DISTANCE_RAMP[::-1],
                                 labels={"abs_error": "|error| (pp)"}, zoom=8, height=380, map_style="carto-positron")
            fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0})
            st.plotly_chart(fig, width="stretch")

    with st.container(border=True):
        st.subheader("Mean absolute error by municipality")
        by_muni = (view.groupby("municipality")[["abs_error", "persistence_abs_error"]].mean()
                   .assign(plots=view.groupby("municipality").size()).sort_values("abs_error", ascending=False))
        st.dataframe(by_muni, width="stretch", column_config={
            "abs_error": st.column_config.NumberColumn(f"{best_name} (pp)", format="%.2f"),
            "persistence_abs_error": st.column_config.NumberColumn("Persistence (pp)", format="%.2f"),
        })

# ── Data ─────────────────────────────────────────────────────────────────────
with tab_data:
    kumamoto = panel[panel["kumamoto"]] if st.toggle("Kumamoto only", value=True) else panel
    munis = st.multiselect("Municipality", sorted(kumamoto["municipality"].dropna().unique()))
    shown = kumamoto if not munis else kumamoto[kumamoto["municipality"].isin(munis)]
    st.dataframe(shown, hide_index=True, width="stretch", height=500)
    st.caption(f"{len(shown):,} plot-years. Source: MLIT Chika-Kouji (地価公示) and prefectural land price survey "
               "(都道府県地価調査), Japan Public Data License 1.0.")
