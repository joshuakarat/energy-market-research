"""Streamlit evidence dashboard for the saved research run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="European Gas Research",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def _load() -> dict[str, object]:
    required = [
        "headline.json",
        "run_manifest.json",
        "data_audit.json",
        "forecast_dataset.parquet",
        "walk_forward_forecasts.parquet",
        "forecast_metrics.csv",
        "model_comparisons.csv",
        "strategy_daily.parquet",
        "trade_ledger.csv",
        "strategy_by_year.csv",
        "strategy_sensitivity.csv",
        "latest_model_coefficients.csv",
        "source_catalog_snapshot.json",
    ]
    missing = [name for name in required if not (OUTPUTS / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing generated artifacts: {', '.join(missing)}. Run python run_analysis.py."
        )
    with (OUTPUTS / "headline.json").open(encoding="utf-8") as handle:
        headline = json.load(handle)
    with (OUTPUTS / "run_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (OUTPUTS / "data_audit.json").open(encoding="utf-8") as handle:
        audit = json.load(handle)
    with (OUTPUTS / "source_catalog_snapshot.json").open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    return {
        "headline": headline,
        "manifest": manifest,
        "audit": audit,
        "catalog": catalog,
        "dataset": pd.read_parquet(OUTPUTS / "forecast_dataset.parquet"),
        "forecasts": pd.read_parquet(OUTPUTS / "walk_forward_forecasts.parquet"),
        "metrics": pd.read_csv(OUTPUTS / "forecast_metrics.csv"),
        "comparisons": pd.read_csv(OUTPUTS / "model_comparisons.csv"),
        "daily": pd.read_parquet(OUTPUTS / "strategy_daily.parquet"),
        "trades": pd.read_csv(
            OUTPUTS / "trade_ledger.csv", parse_dates=["entry_date", "exit_date"]
        ),
        "by_year": pd.read_csv(OUTPUTS / "strategy_by_year.csv"),
        "sensitivity": pd.read_csv(OUTPUTS / "strategy_sensitivity.csv"),
        "coefficients": pd.read_csv(OUTPUTS / "latest_model_coefficients.csv"),
    }


def _pct(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}%"


def _theme(figure: go.Figure, *, height: int = 430) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
    )
    return figure


try:
    data = _load()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

headline = data["headline"]
manifest = data["manifest"]
audit = data["audit"]
dataset = data["dataset"]
forecasts = data["forecasts"]
metrics = data["metrics"]
comparisons = data["comparisons"]
daily = data["daily"]
trades = data["trades"]
by_year = data["by_year"]
sensitivity = data["sensitivity"]
coefficients = data["coefficients"]

st.title("European Gas Market Research")
st.caption(
    "Point-in-time physical features · purged walk-forward forecasts · observed-session strategy audit"
)
st.info(
    f"Historical snapshot: {headline['sample_start']} to {headline['sample_end']}. "
    "This is not a live signal or investment recommendation."
)

with st.sidebar:
    st.header("Evidence bundle")
    st.code(f"run {manifest['run_id']}", language=None)
    st.write(f"**Input SHA** `{manifest['input']['sha256'][:12]}…`")
    st.write(f"**Git revision** `{(manifest.get('git_revision') or 'unavailable')[:12]}`")
    st.write(f"**Generated** {manifest['generated_at_utc'][:19]} UTC")
    st.divider()
    st.write("**Interpretation rule**")
    st.write(
        "A lower QLIKE is better. A challenger is not called superior unless its "
        "HAC p-value is below 0.05 and its block-bootstrap interval excludes zero."
    )

col1, col2, col3, col4 = st.columns(4)
col1.metric("Observed TTF sessions", f"{headline['observed_market_sessions']:,}")
col2.metric("Walk-forward forecasts", f"{headline['oos_forecasts']:,}")
col3.metric(
    "Storage model ΔQLIKE",
    _pct(headline["har_storage_qlike_improvement_pct"], 2),
    help="Positive means lower loss than HAR overall.",
)
col4.metric(
    "HAC p-value",
    f"{headline['har_storage_hac_p_value']:.3f}",
    help="Overlapping-target dependence-robust test.",
)

overview_tab, forecast_tab, strategy_tab, provenance_tab = st.tabs(
    ["Research design", "Forecast evidence", "Strategy audit", "Data & reproducibility"]
)

with overview_tab:
    st.subheader("Question and decision rule")
    st.markdown(
        """
        **Question:** do lagged storage, LNG send-out, and heating-demand variables improve
        five-session TTF close-to-close variance forecasts beyond a HAR benchmark?

        **Primary challenger:** HAR + storage scarcity + abnormal withdrawal pressure.
        **Context challenger:** HAR + storage + LNG + HDD. Hyperparameters are re-selected
        only inside each expanding training window. Five sessions are purged before every
        test date so no training label overlaps the forecast horizon.
        """
    )
    chart_data = dataset[["ttf_price", "storage_scarcity_z"]].dropna().reset_index()
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=chart_data["date"],
            y=chart_data["ttf_price"],
            name="TTF proxy (left)",
            line=dict(color="#38BDF8"),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=chart_data["date"],
            y=chart_data["storage_scarcity_z"],
            name="Storage scarcity z (right)",
            yaxis="y2",
            line=dict(color="#F59E0B"),
        )
    )
    figure.update_layout(
        title="Market price and point-in-time storage scarcity",
        yaxis=dict(title="TTF proxy"),
        yaxis2=dict(title="Scarcity z", overlaying="y", side="right", zeroline=True),
    )
    st.plotly_chart(_theme(figure), width="stretch")

    st.subheader("Controls that change the conclusion")
    controls = pd.DataFrame(
        [
            ["Availability", "Two-calendar-day lag before physical data can enter a session"],
            ["Returns", "Recomputed from observed closes; weekends and forward fills excluded"],
            ["Selection", "Gap-aware inner time-series CV inside each training window"],
            ["Leakage", "Five-session purge matching the complete forward target"],
            ["Inference", "HAC errors plus 10-session moving-block bootstrap"],
            ["Renewables", "Legacy SMARD fields quarantined after filter-ID audit"],
        ],
        columns=["Control", "Implementation"],
    )
    st.dataframe(controls, hide_index=True, width="stretch")

with forecast_tab:
    overall = metrics.loc[metrics["period"] == "overall"].copy()
    overall["model"] = overall["model"].replace(
        {"har": "HAR", "har_storage": "HAR + storage", "har_physical": "HAR + physical"}
    )
    figure = px.bar(
        overall,
        x="model",
        y="qlike",
        color="model",
        title="Overall out-of-sample QLIKE (lower is better)",
        text_auto=".3f",
        color_discrete_sequence=["#94A3B8", "#38BDF8", "#F59E0B"],
    )
    st.plotly_chart(_theme(figure), width="stretch")

    rolling = forecasts[["actual_variance", "forecast_har", "forecast_har_storage"]].copy()
    rolling = rolling.rolling(21, min_periods=10).mean().reset_index()
    rolling = rolling.melt("date", var_name="series", value_name="variance")
    rolling["series"] = rolling["series"].replace(
        {
            "actual_variance": "Actual",
            "forecast_har": "HAR",
            "forecast_har_storage": "HAR + storage",
        }
    )
    figure = px.line(
        rolling,
        x="date",
        y="variance",
        color="series",
        title="21-session mean five-session variance: forecasts vs realised",
        color_discrete_map={"Actual": "#F8FAFC", "HAR": "#94A3B8", "HAR + storage": "#38BDF8"},
    )
    st.plotly_chart(_theme(figure), width="stretch")

    storage_comparison = comparisons.loc[comparisons["challenger"] == "har_storage"].copy()
    storage_comparison["error_minus"] = (
        storage_comparison["qlike_improvement_pct"] - storage_comparison["improvement_ci_low_pct"]
    )
    storage_comparison["error_plus"] = (
        storage_comparison["improvement_ci_high_pct"] - storage_comparison["qlike_improvement_pct"]
    )
    figure = go.Figure(
        go.Scatter(
            x=storage_comparison["qlike_improvement_pct"],
            y=storage_comparison["period"],
            mode="markers",
            error_x=dict(
                type="data",
                symmetric=False,
                array=storage_comparison["error_plus"],
                arrayminus=storage_comparison["error_minus"],
            ),
            marker=dict(size=10, color="#38BDF8"),
        )
    )
    figure.add_vline(x=0, line_dash="dash", line_color="#F8FAFC")
    figure.update_layout(title="Storage challenger QLIKE improvement with 95% block-bootstrap CI")
    st.plotly_chart(_theme(figure, height=480), width="stretch")

    st.warning(
        "The overall interval includes zero and 2024 performance is worse than HAR. "
        "The defensible result is a null: physical features do not show stable incremental "
        "forecast value in this snapshot."
    )
    with st.expander("Exact forecast metrics and tests"):
        st.dataframe(metrics, hide_index=True, width="stretch")
        st.dataframe(comparisons, hide_index=True, width="stretch")
    with st.expander("Latest standardised coefficients"):
        st.dataframe(coefficients, hide_index=True, width="stretch")

with strategy_tab:
    strategy = headline["exploratory_strategy"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Non-overlapping trades", strategy["n_trades"])
    c2.metric("Net total return", f"{strategy['total_return']:.1%}")
    c3.metric("Session Sharpe", f"{strategy['sharpe']:.2f}")
    c4.metric("Maximum drawdown", f"{strategy['max_drawdown']:.1%}")
    st.caption(
        f"Sharpe moving-block 95% interval: {strategy['sharpe_ci_low_95']:.2f} to "
        f"{strategy['sharpe_ci_high_95']:.2f}; {strategy['side_cost_bps']:.0f} bps per side."
    )
    figure = px.line(
        daily.reset_index(),
        x="date",
        y="equity",
        title="Exploratory storage-regime strategy equity",
    )
    figure.update_traces(line_color="#38BDF8")
    st.plotly_chart(_theme(figure), width="stretch")

    figure = px.bar(
        by_year,
        x="year",
        y="return",
        color="return",
        color_continuous_scale=["#EF4444", "#E2E8F0", "#22C55E"],
        color_continuous_midpoint=0,
        title="Net return by calendar year",
        text_auto=".1%",
    )
    st.plotly_chart(_theme(figure), width="stretch")
    st.warning(
        "This rule is a retrospective sanity check on a free front-month proxy, not the "
        "primary statistical result. Performance decays to negative in 2024; contract rolls, "
        "intraday execution and exchange-specific margin are not modelled."
    )
    with st.expander("Parameter and cost sensitivity"):
        st.dataframe(sensitivity, hide_index=True, width="stretch")
    with st.expander("Trade ledger"):
        st.dataframe(trades, hide_index=True, width="stretch")

with provenance_tab:
    st.subheader("Snapshot audit")
    audit_table = pd.DataFrame(
        [
            [key, json.dumps(value) if isinstance(value, (list, dict)) else str(value)]
            for key, value in audit.items()
            if key != "missing_fraction"
        ],
        columns=["Check", "Value"],
    )
    st.dataframe(audit_table, hide_index=True, width="stretch")
    st.write("**Missing fraction by required field**")
    st.dataframe(
        pd.DataFrame(audit["missing_fraction"].items(), columns=["Field", "Missing fraction"]),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Source catalog")
    source_rows = []
    for source in data["catalog"]["sources"]:
        source_rows.append(
            {
                "Provider": source["provider"],
                "Product": source["product"],
                "Model eligible": source["model_eligible"],
                "Timing": source["publication"],
                "Caveat": source.get("caveat", ""),
                "URL": source["url"],
            }
        )
    st.dataframe(pd.DataFrame(source_rows), hide_index=True, width="stretch")

    st.subheader("Artifact hashes")
    artifacts = pd.DataFrame(
        [
            {"Artifact": name, "SHA-256": values["sha256"], "Bytes": values["bytes"]}
            for name, values in manifest["artifacts"].items()
        ]
    )
    st.dataframe(artifacts, hide_index=True, width="stretch")
