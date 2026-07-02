"""
European Energy Signal System — Live Dashboard
Designed to match the quality of the working app.py.
"""
from __future__ import annotations
import json, logging, warnings, traceback
import numpy as np, pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from config import SIGNAL_ENTRY_THRESHOLD, SIGNAL_HOLDING_PERIOD, SIGNAL_WEIGHTS

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="European Energy Signals",
    page_icon="⚡", layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette (matching app.py aesthetic) ────────────────────────────────
C = {
    "ink":       "#122033",
    "muted":     "#667085",
    "paper":     "#F6F0E6",
    "panel":     "rgba(255,255,255,0.82)",
    "line":      "#E2D7C7",
    "teal":      "#0E5965",
    "teal_lt":   "#D8EEF0",
    "copper":    "#B96A35",
    "gold":      "#DDAA4B",
    "green":     "#237A57",
    "red":       "#A6423A",
    "bg1":       "#F8F2E8",
    "bg2":       "#FBF8F2",
    "bg3":       "#F2E7D8",
}
REGIME_C = {"scarcity": C["red"], "normal": C["teal"], "oversupply": C["green"]}
CHART = {"displaylogo": False, "responsive": True,
         "modeBarButtonsToRemove": ["lasso2d","select2d"]}
EVENTS = {
    "2021-10-01":"Supply Crunch", "2022-02-24":"Ukraine Invasion",
    "2022-06-16":"NS1 Reduced",   "2022-09-05":"NS1 Halted",
    "2023-01-01":"Normalisation",
}


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert #RRGGBB to a Plotly-compatible rgba() colour string."""
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def quiet_dashboard_logs() -> None:
    """Keep Streamlit terminal output focused while preserving warnings/errors."""
    logging.getLogger().setLevel(logging.WARNING)
    for name in ["data.pipeline", "signals.signals", "strategy.strategy", "analysis.analysis"]:
        logging.getLogger(name).setLevel(logging.WARNING)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(f"""<style>
.stApp {{
    background:
        radial-gradient(circle at top left,  rgba(14,89,101,0.12),  transparent 28%),
        radial-gradient(circle at top right, rgba(221,170,75,0.16), transparent 30%),
        linear-gradient(180deg, {C["bg1"]} 0%, {C["bg2"]} 42%, {C["bg3"]} 100%);
    color: {C["ink"]};
}}
[data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
[data-testid="stMain"],
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] td,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] th {{
    color: {C["ink"]} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong {{
    color: {C["ink"]} !important;
}}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] a {{
    color: {C["teal"]} !important;
}}
[data-testid="stMain"] [data-testid="stMetricLabel"] p,
[data-testid="stMain"] [data-testid="stMetricValue"] {{
    color: {C["ink"]} !important;
}}
[data-testid="stMain"] [data-testid="stMetricDelta"] {{
    color: {C["muted"]} !important;
}}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] p {{
    color: {C["muted"]} !important;
    font-weight: 750 !important;
}}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{
    color: {C["copper"]} !important;
}}
[data-testid="stMain"] [data-testid="stTabs"] [role="tab"] {{
    border-radius: 999px 999px 0 0;
}}
[data-testid="stMain"] hr {{
    border-color: {C["line"]} !important;
}}
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #143047 0%, {C["teal"]} 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] .stMarkdown {{ color: #FFF8EA !important; }}

/* Hero card */
.hero {{
    position: relative; overflow: hidden;
    padding: 2.2rem 2.4rem; border-radius: 28px;
    background: linear-gradient(135deg,
        rgba(255,255,255,0.90) 0%,
        rgba(216,238,240,0.70) 100%);
    border: 1px solid rgba(18,32,51,0.08);
    box-shadow: 0 20px 60px rgba(18,32,51,0.09);
    margin-bottom: 1.1rem;
}}
.hero::after {{
    content:""; position:absolute;
    width:240px; height:240px; top:-90px; right:-70px; border-radius:999px;
    background: radial-gradient(circle, rgba(185,106,53,0.22), transparent 70%);
}}
.eyebrow {{
    text-transform: uppercase; letter-spacing: 0.18em;
    font-size: 0.70rem; font-weight: 800;
    color: {C["teal"]}; margin-bottom: 0.55rem;
}}
.htitle {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(1.9rem, 4vw, 3.0rem);
    line-height: 1.05; color: {C["ink"]};
    margin: 0 0 0.55rem 0;
}}
.hcopy {{
    max-width: 62rem; font-size: 0.98rem;
    line-height: 1.75; color: {C["muted"]}; margin: 0;
}}

/* Section card */
.scard {{
    padding: 1.2rem 1.4rem; border-radius: 18px;
    background: {C["panel"]};
    border: 1px solid rgba(18,32,51,0.08);
    box-shadow: 0 4px 18px rgba(18,32,51,0.05);
    margin-bottom: 0.8rem;
}}
.stitle {{ font-weight: 800; font-size: 1.02rem; color: {C["ink"]}; }}
.scopy  {{ font-size: 0.88rem; color: {C["muted"]}; margin-top: 0.25rem; }}

/* KPI card */
.kpi {{
    padding: 1.1rem 1.2rem; border-radius: 16px;
    background: {C["panel"]};
    border: 1px solid rgba(18,32,51,0.07);
    box-shadow: 0 3px 14px rgba(18,32,51,0.05);
    text-align: center;
}}
.klabel {{ font-size: 0.68rem; font-weight: 800; letter-spacing: 0.10em;
           text-transform: uppercase; color: {C["muted"]}; margin-bottom: 0.25rem; }}
.kval   {{ font-size: 1.75rem; font-weight: 800; color: {C["ink"]}; line-height: 1; }}
.ksub   {{ font-size: 0.75rem; color: {C["muted"]}; margin-top: 0.2rem; }}

/* Regime badge */
.badge {{
    display: inline-block; padding: 0.25rem 0.8rem;
    border-radius: 999px; font-size: 0.78rem;
    font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
}}
</style>""", unsafe_allow_html=True)


# ── Component helpers ─────────────────────────────────────────────────────────
def hero(eyebrow, title, body=""):
    body_html = f"<p class='hcopy'>{body}</p>" if body else ""
    st.markdown(
        f"<div class='hero'><div class='eyebrow'>{eyebrow}</div>"
        f"<div class='htitle'>{title}</div>{body_html}</div>",
        unsafe_allow_html=True,
    )


def kpi(label, value, sub="", colour=None):
    vstyle = f"color:{colour};" if colour else ""
    st.markdown(
        f"<div class='kpi'><div class='klabel'>{label}</div>"
        f"<div class='kval' style='{vstyle}'>{value}</div>"
        f"<div class='ksub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def scard(title, body=""):
    body_html = f"<div class='scopy'>{body}</div>" if body else ""
    st.markdown(
        f"<div class='scard'><div class='stitle'>{title}</div>{body_html}</div>",
        unsafe_allow_html=True,
    )


def base_fig(fig, h=380, legend_y=-0.20):
    fig.update_layout(
        height=h, hovermode="x unified",
        plot_bgcolor="rgba(255,255,255,0)",
        paper_bgcolor="rgba(255,255,255,0)",
        font=dict(color=C["ink"], family="Inter,system-ui,sans-serif", size=12),
        margin=dict(l=52, r=18, t=28, b=52),
        legend=dict(orientation="h", y=legend_y, font_size=11,
                    bgcolor="rgba(255,255,255,0)"),
    )
    fig.update_xaxes(showgrid=True, gridcolor=C["line"], linecolor=C["line"],
                     zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=C["line"], linecolor=C["line"],
                     zeroline=False)
    return fig


def vlines(fig, **kw):
    """Vertical event markers — NO annotation_text (avoids Plotly crash)."""
    for d in EVENTS:
        kw2 = dict(x=d, line_dash="dot",
                   line_color="rgba(18,32,51,0.20)", line_width=1)
        kw2.update(kw)
        fig.add_vline(**kw2)
    return fig


def event_caption():
    st.caption("Events: " + "  |  ".join(
        f"**{d}** {lbl}" for d, lbl in EVENTS.items()))


def weight_label(key: str) -> str:
    """Render configured composite weights in the UI."""
    return f"{SIGNAL_WEIGHTS.get(key, 0.0) * 100:.0f}% weight"


def lag_phrase(lags: list[int]) -> str:
    """Readable lag summary for Granger results."""
    if not lags:
        return "no 5% composite lags"
    if len(lags) == 1:
        return f"{lags[0]} day"
    if lags == list(range(min(lags), max(lags) + 1)):
        return f"{min(lags)}-{max(lags)} days"
    return ", ".join(str(lag) for lag in lags[:-1]) + f" and {lags[-1]} days"


def get_status():
    try:
        with open("data/cache/metadata.json") as f:
            return json.load(f).get("data_status", {})
    except Exception:
        return {}


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_all():
    from research_outputs import load_research_outputs

    quiet_dashboard_logs()
    return load_research_outputs(recompute_if_missing=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
def sidebar(data):
    sig    = data["signals"]
    lat    = sig.iloc[-1]  if len(sig) else {}
    regime = str(lat.get("regime","normal")) if hasattr(lat,"get") else "normal"
    comp   = float(lat.get("composite",0))   if hasattr(lat,"get") else 0.0
    rdate  = str(sig.index[-1].date())       if len(sig) else "N/A"

    st.sidebar.markdown(f"""
    <div style="text-align:center;padding:1.2rem 0 1rem;
                border-bottom:1px solid rgba(255,255,255,.12);margin-bottom:1rem;">
      <div style="font-size:2.2rem;">⚡</div>
      <div style="color:#FFF8EA;font-weight:800;font-size:1.08rem;margin-top:.3rem;">
        Energy Signals
      </div>
      <div style="color:rgba(255,248,234,.5);font-size:.72rem;">
        Physical → Financial Lead-Lag
      </div>
    </div>""", unsafe_allow_html=True)

    emoji  = {"scarcity":"⚠️","normal":"✅","oversupply":"📦"}.get(regime,"✅")
    rc     = {"scarcity":"#e88","normal":"#8de","oversupply":"#8d8"}.get(regime,"#8de")
    st.sidebar.markdown(
        f"**Regime:** <span style='color:{rc};'>{emoji} {regime.upper()}</span>",
        unsafe_allow_html=True)
    st.sidebar.markdown(f"**Signal:** `{comp:+.2f} σ`")
    st.sidebar.markdown(f"**Date:** `{rdate}`")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Data Sources**")
    status = data.get("status", get_status())
    for k, lbl in {
        "storage":    "⛽ Storage (GIE AGSI+)",
        "lng":        "🚢 LNG (GIE ALSI)",
        "weather":    "🌡️ Weather (Open-Meteo)",
        "ttf":        "📈 TTF Gas (Yahoo)",
        "carbon":     "🌿 Carbon EUA (Yahoo)",
        "power_DE":   "⚡ DE Power (ENTSO-E)",
        "power_FR":   "⚡ FR Power (ENTSO-E)",
        "power_NL":   "⚡ NL Power (ENTSO-E)",
        "power_BE":   "⚡ BE Power (ENTSO-E)",
        "power_IT":   "⚡ IT Power (ENTSO-E)",
        "renewables": "💨 Renewables (SMARD)",
    }.items():
        v    = status.get(k, "?")
        icon = "🟢" if v=="real" else ("🟡" if "fill" in str(v) else "⚪")
        st.sidebar.markdown(f"{icon} {lbl}")

    st.sidebar.markdown("---")
    st.sidebar.caption("Build: GIE · ENTSO-E · SMARD · Open-Meteo · Yahoo Finance")


# ══════════════════════════════════════════════════════════════
# TAB 1 — LIVE SIGNALS
# ══════════════════════════════════════════════════════════════
def tab_signals(data):
    sig = data["signals"]
    hero("Physical Market Intelligence · Live",
         "⚡ European Energy Signals",
         "Four physically-motivated signals — gas storage deviation, LNG supply surprise, "
         "temperature-driven demand, and renewable generation gap — combined into a composite "
         "research signal for testing whether physical fundamentals lead TTF gas returns.")

    if sig.empty:
        st.warning("No signal data available."); return

    lat  = sig.iloc[-1]
    prev = sig.iloc[-2] if len(sig) > 1 else sig.iloc[-1]

    # KPI row
    c1,c2,c3,c4,c5 = st.columns(5)
    for col_obj, nm, lb, sub in [
        (c1,"composite",         "Composite Signal","Normalised σ"),
        (c2,"sdi",               "Storage SDI",     weight_label("storage_deviation")),
        (c3,"lng_surprise",      "LNG Surprise",    weight_label("lng_surprise")),
        (c4,"hdd_anomaly",       "Heating Demand",  weight_label("heating_anomaly")),
        (c5,"renewable_surprise","Renewable Gap",   weight_label("renewable_surprise")),
    ]:
        v  = float(lat[nm])
        pv = float(prev[nm])
        col_obj.metric(lb, f"{v:+.2f}", f"{v-pv:+.3f}", help=sub)

    # Regime badge
    regime = str(lat.get("regime","normal"))
    rcolour= REGIME_C.get(regime, C["teal"])
    st.markdown(
        f"<br>Market Regime: "
        f"<span class='badge' style='background:{rcolour}20;"
        f"color:{rcolour};border:1px solid {rcolour}50;'>{regime.upper()}</span>"
        f"  <span style='color:{C['muted']};font-size:.85rem;'>as of {sig.index[-1].date()}</span>",
        unsafe_allow_html=True)

    st.markdown("---")

    # Signal chart
    scard("Signal History — Last 18 Months",
          "Composite (top) and individual components (bottom). "
          f"Dashed lines = strategy entry thresholds ±{SIGNAL_ENTRY_THRESHOLD:.2f}σ.")

    recent = sig.iloc[-550:] if len(sig)>=550 else sig
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         row_heights=[0.60, 0.40], vertical_spacing=0.07,
                         subplot_titles=("Composite Signal","Components"))

    # Regime shading on composite panel
    for r, c in REGIME_C.items():
        mask = recent["regime"] == r
        if not mask.any(): continue
        runs = _get_runs(mask)
        for rs, re in runs:
            fig.add_vrect(x0=recent.index[rs], x1=recent.index[min(re, len(recent)-1)],
                          fillcolor=c, opacity=0.06, line_width=0, row=1, col=1)

    fig.add_trace(go.Scatter(
        x=recent.index, y=recent["composite"],
        name="Composite", line=dict(color=C["teal"], width=2.5),
        fill="tozeroy", fillcolor=hex_to_rgba(C["teal_lt"], 0.27)), row=1,col=1)
    for y, c_col, n in [
        (SIGNAL_ENTRY_THRESHOLD, C["green"], "Long threshold"),
        (-SIGNAL_ENTRY_THRESHOLD, C["red"], "Short threshold"),
    ]:
        fig.add_hline(y=y, line_dash="dot", line_color=c_col,
                      opacity=0.60, row=1, col=1)

    for nm, col, dash in [
        ("sdi",               C["copper"], "solid"),
        ("hdd_anomaly",       C["teal"],   "dot"),
        ("lng_surprise",      C["red"],    "dash"),
        ("renewable_surprise",C["gold"],   "dot"),
    ]:
        if nm in recent.columns:
            fig.add_trace(go.Scatter(
                x=recent.index, y=recent[nm],
                name=nm.replace("_"," ").title(),
                line=dict(color=col, width=1.2, dash=dash),
                opacity=0.80), row=2,col=1)

    vlines(fig)
    base_fig(fig, 480)
    fig.update_yaxes(title_text="σ", row=1,col=1)
    fig.update_yaxes(title_text="σ", row=2,col=1)
    st.plotly_chart(fig, width="stretch", config=CHART)
    event_caption()


def _get_runs(mask):
    """Return (start, end) index pairs for consecutive True runs."""
    runs, in_run, start = [], False, 0
    arr = mask.values
    for i, v in enumerate(arr):
        if v and not in_run:
            start, in_run = i, True
        elif not v and in_run:
            runs.append((start, i-1))
            in_run = False
    if in_run:
        runs.append((start, len(arr)-1))
    return runs


# ══════════════════════════════════════════════════════════════
# TAB 2 — BACKTEST
# ══════════════════════════════════════════════════════════════
def tab_backtest(data):
    bt   = data["backtest"]
    perf = data["perf"]

    hero(f"Walk-Forward Validation · {SIGNAL_HOLDING_PERIOD}-Day Fixed Horizon",
         "📈 Backtest Performance",
         f"Fixed {SIGNAL_HOLDING_PERIOD}-day holding period aligned to the measured predictive window. "
         "Walk-forward: train on all prior years, test on each year 2020–2024. "
         "Transaction costs 0.1%. Position sizing: Kelly-inspired, capped at 2% per slot.")

    if bt.empty or not perf:
        st.warning("No backtest data."); return

    o  = perf["overall"]
    c1,c2,c3,c4,c5 = st.columns(5)
    sharpe_col = C["green"] if o["sharpe_ratio"] > 0 else C["red"]
    for col_obj, lbl, val, sub, col in [
        (c1,"Sharpe Ratio",    f"{o['sharpe_ratio']:.3f}",   "Annualised",   sharpe_col),
        (c2,"Ann. Return",     f"{o['ann_return_pct']:+.2f}%","Walk-forward", None),
        (c3,"Max Drawdown",    f"{o['max_drawdown_pct']:.1f}%","Worst period",C["red"]),
        (c4,"Win Rate",        f"{o['win_rate_pct']:.0f}%",  "of trades",    None),
        (c5,"Profit Factor",   f"{o['profit_factor']:.2f}",  "> 1 profitable",None),
    ]:
        with col_obj:
            kpi(lbl, val, sub, col)

    st.markdown("---")

    ca, cb = st.columns([2, 1])

    with ca:
        scard("Cumulative Net P&L  (Walk-Forward, 2020–2024)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=bt.index, y=bt["cum_net_pnl"]*100,
            name="Net P&L (%)", line=dict(color=C["teal"], width=2.5),
            fill="tozeroy", fillcolor=hex_to_rgba(C["teal_lt"], 0.33)))
        fig.add_trace(go.Scatter(
            x=bt.index, y=bt["drawdown"]*100,
            name="Drawdown", line=dict(color=C["red"], width=1),
            fill="tozeroy", fillcolor=hex_to_rgba(C["red"], 0.13), yaxis="y2"))
        vlines(fig)
        base_fig(fig, 300)
        fig.update_layout(
            yaxis =dict(title="Cumulative P&L (%)"),
            yaxis2=dict(title="Drawdown (%)",overlaying="y",side="right",showgrid=False))
        st.plotly_chart(fig, width="stretch", config=CHART)
        event_caption()

        scard("Rolling 252-Day Sharpe Ratio")
        ret = bt["net_pnl"].fillna(0)
        rs  = (ret.rolling(252).mean()*252) / (ret.rolling(252).std()*np.sqrt(252)+1e-10)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=rs.index, y=rs, fill="tozeroy",
            fillcolor=hex_to_rgba(C["teal_lt"], 0.27),
            line=dict(color=C["teal"],width=2), name="Rolling Sharpe (252d)"))
        fig2.add_hline(y=0, line_dash="dash", line_color=C["muted"], opacity=0.5)
        fig2.add_hline(y=1, line_dash="dot",  line_color=C["green"], opacity=0.5)
        vlines(fig2)
        base_fig(fig2, 240)
        st.plotly_chart(fig2, width="stretch", config=CHART)

    with cb:
        by_yr = perf.get("by_year", pd.DataFrame())
        if not by_yr.empty:
            scard("Annual Breakdown")
            fig3 = px.bar(by_yr, x="year", y="ann_return_pct",
                color="ann_return_pct",
                color_continuous_scale=[[0,C["red"]],[0.5,C["gold"]],[1,C["green"]]],
                color_continuous_midpoint=0,
                text="ann_return_pct",
                labels={"ann_return_pct":"Return (%)","year":""})
            fig3.update_traces(texttemplate="%{text:.1f}%",textposition="outside")
            base_fig(fig3, 300)
            fig3.update_layout(coloraxis_showscale=False,showlegend=False)
            st.plotly_chart(fig3, width="stretch", config=CHART)

        by_r = perf.get("by_regime", pd.DataFrame())
        if not by_r.empty:
            scard("Performance by Regime")
            for _, row in by_r.iterrows():
                r  = row["regime"]
                bc = REGIME_C.get(r, C["teal"])
                s  = row["sharpe"]
                sc = C["green"] if s>0 else C["red"]
                st.markdown(
                    f"<div style='padding:.7rem 1rem;border-radius:12px;"
                    f"background:{C['panel']};border-left:4px solid {bc};"
                    f"margin-bottom:.5rem;font-size:.88rem;'>"
                    f"<b style='color:{bc};'>{r.upper()}</b>&emsp;"
                    f"Sharpe <b style='color:{sc};'>{s:.3f}</b>&emsp;"
                    f"Win {row['win_rate_pct']:.0f}%&emsp;"
                    f"<span style='color:#667085;'>({int(row['n_days'])} days)</span>"
                    f"</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 3 — STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════════
def tab_analysis(data):
    stats = data["stats"]
    perf = data.get("perf", {})
    hero("Econometric Validation",
         "🔬 Statistical Analysis",
         "Granger causality tests whether physical signals improve forecasts of TTF returns. "
         "Regime analysis checks whether the relationship changes across market conditions. "
         "Scarcity-risk tests ask whether physical tightness identifies fragile markets.")

    # Granger heatmap
    scard("Granger Causality — Physical Signals → TTF Price Changes",
          "Green = reject H₀ after Benjamini-Hochberg FDR correction across tested "
          "signal/lag combinations. Raw p-values are retained for transparency.")
    granger = stats.get("granger", pd.DataFrame())
    if not granger.empty:
        pivot = granger.pivot_table(index="signal",columns="lag_days",
                                     values="p_value_fdr",aggfunc="first").fillna(1.0)
        mat   = (pivot < 0.05).astype(int)
        fig   = px.imshow(mat,
            color_continuous_scale=[[0,"#FEF3C7"],[1,C["green"]]],
            labels={"x":"Lag (days)","y":"Signal","color":"Significant"},
            text_auto=True, aspect="auto")
        fig.update_coloraxes(showscale=False)
        base_fig(fig, 260)
        st.plotly_chart(fig, width="stretch", config=CHART)
        # Best result highlight
        cg   = granger[granger["signal"]=="composite"]
        best = cg.loc[cg["p_value"].idxmin()] if not cg.empty else None
        sig_lags = sorted(cg[cg["significant"]]["lag_days"].tolist())
        raw_sig_lags = sorted(cg[cg["significant_uncorrected"]]["lag_days"].tolist()) \
            if "significant_uncorrected" in cg.columns else []
        if best is not None:
            if sig_lags:
                st.markdown(
                    f"**Composite signal:** FDR-significant at **{lag_phrase(sig_lags)}**  ·  "
                    f"Best raw p-value: **{best['p_value']:.4f}** at lag "
                    f"**{int(best['lag_days'])}** days  ·  "
                    f"FDR p-value: **{best['p_value_fdr']:.4f}**")
            elif raw_sig_lags:
                st.markdown(
                    f"**Composite signal:** raw p<0.05 at **{lag_phrase(raw_sig_lags)}**, "
                    f"but **no composite lag survives 5% FDR correction**  ·  "
                    f"Best raw p-value: **{best['p_value']:.4f}** at lag "
                    f"**{int(best['lag_days'])}** days  ·  "
                    f"FDR p-value: **{best['p_value_fdr']:.4f}**")
            else:
                st.markdown(
                    f"**Composite signal:** no 5% significant lags after FDR correction  ·  "
                    f"Best raw p-value: **{best['p_value']:.4f}** at lag "
                    f"**{int(best['lag_days'])}** days  ·  "
                    f"FDR p-value: **{best['p_value_fdr']:.4f}**")

    diag_col, stat_col = st.columns(2)
    with diag_col:
        signal_diag = stats.get("signal_diagnostics", {})
        component_diag = signal_diag.get("component_summary", pd.DataFrame()) \
            if isinstance(signal_diag, dict) else pd.DataFrame()
        diag_meta = signal_diag.get("metadata", {}) if isinstance(signal_diag, dict) else {}
        scard("Composite Dominance Check",
              "The composite is intentionally storage-led. This table makes the "
              "weighting choice explicit rather than implying four equal drivers.")
        if diag_meta:
            st.markdown(
                f"**Storage weight:** {diag_meta.get('storage_weight_pct', 0):.1f}%  ·  "
                f"**corr(composite, SDI):** {diag_meta.get('composite_sdi_corr', 0):.3f}"
            )
        if not component_diag.empty:
            cols = [
                "signal", "configured_weight_pct", "corr_with_composite",
                "abs_weighted_std_share_pct"
            ]
            st.dataframe(
                component_diag[[c for c in cols if c in component_diag.columns]]
                .style.format({
                    "configured_weight_pct": "{:.1f}%",
                    "corr_with_composite": "{:+.3f}",
                    "abs_weighted_std_share_pct": "{:.1f}%",
                }),
                width="stretch",
                hide_index=True,
            )

    with stat_col:
        stationarity = stats.get("stationarity", pd.DataFrame())
        scard("Stationarity Diagnostics",
              "ADF H₀ = unit root; KPSS H₀ = stationary. Granger inputs should "
              "ideally pass both checks.")
        if not stationarity.empty:
            core = stationarity[
                stationarity["series"].isin(["ttf_log_return", "composite", "sdi"])
            ].copy()
            show = core if not core.empty else stationarity.head(6)
            st.dataframe(
                show[[
                    "series", "adf_p_value", "kpss_p_value", "stationarity_pass"
                ]].style.format({
                    "adf_p_value": "{:.4f}",
                    "kpss_p_value": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
            )

    # Direction-vs-fragility verdict
    risk = stats.get("scarcity_risk", {})
    risk_summary = risk.get("target_summary", pd.DataFrame())
    if not risk_summary.empty:
        scard("Research Verdict — Direction vs. Market Fragility",
              "The project no longer forces a weak directional-alpha story. "
              "It compares simple direction evidence with next-week volatility "
              "and large-move risk.")
        direction_result = "raw-only / modest"
        direction_interp = "Not standalone alpha."
        if not granger.empty:
            cg = granger[granger["signal"] == "composite"]
            if not cg.empty and cg["significant"].any():
                direction_result = "FDR-supported but modest"
            elif not cg.empty and not cg.get("significant_uncorrected", pd.Series(False)).any():
                direction_result = "weak"
        overall = perf.get("overall", {}) if isinstance(perf, dict) else {}
        if overall:
            direction_interp = f"Backtest Sharpe {overall.get('sharpe_ratio', 0):.3f}; not standalone alpha."

        verdict = pd.concat([
            pd.DataFrame([{
                "Target": "TTF direction",
                "Result": direction_result,
                "Interpretation": direction_interp,
            }]),
            risk_summary.rename(columns={
                "target": "Target",
                "result": "Result",
                "interpretation": "Interpretation",
            })[["Target", "Result", "Interpretation"]],
        ], ignore_index=True)
        st.dataframe(verdict, width="stretch", hide_index=True)

        meta = risk.get("metadata", {})
        threshold = meta.get("large_move_threshold_pct")
        if threshold is not None:
            st.caption(
                f"Large move = top 20% absolute next-week TTF moves "
                f"(threshold ≈ {threshold:.2f}%). High/low groups are feature quintiles."
            )

        plot_df = risk_summary.copy()
        if {"target", "high_target", "low_target"}.issubset(plot_df.columns):
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=plot_df["target"], y=plot_df["high_target"],
                name="High feature quintile", marker_color=C["red"]))
            fig.add_trace(go.Bar(
                x=plot_df["target"], y=plot_df["low_target"],
                name="Low feature quintile", marker_color=C["green"]))
            base_fig(fig, 310)
            fig.update_layout(
                barmode="group",
                yaxis_title="Target value (%)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig, width="stretch", config=CHART)

        robust = risk.get("robustness", pd.DataFrame())
        if not robust.empty:
            st.markdown("**Scarcity-volatility robustness**")
            cols = [
                c for c in [
                    "period", "high_vol_pct", "low_vol_pct",
                    "uplift_pct", "p_value", "p_value_fdr"
                ] if c in robust.columns
            ]
            st.dataframe(
                robust[cols].style.format({
                    "high_vol_pct": "{:.2f}",
                    "low_vol_pct": "{:.2f}",
                    "uplift_pct": "{:+.2f}",
                    "p_value": "{:.4f}",
                    "p_value_fdr": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
            )

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        nl = stats.get("nonlinearity", {})
        scard(f"Asymmetric Price Impact ({nl.get('horizon_days', 7)}-Day Forward Return)",
              "Top 40% SDI = scarcity (storage low). Bottom 40% = surplus (storage high).")
        if nl:
            sc, su = nl.get("scarcity_avg_ret",0), nl.get("surplus_avg_ret",0)
            ar     = nl.get("asymmetry_ratio", 1)
            fig    = go.Figure(go.Bar(
                x=["Scarcity\n(Storage Low)", "Surplus\n(Storage High)"],
                y=[sc, su],
                text=[f"{sc:+.3f}%", f"{su:+.3f}%"],
                textposition="outside",
                marker_color=[C["red"], C["green"]],
                marker_line_color=[C["ink"],C["ink"]], marker_line_width=1,
            ))
            base_fig(fig, 300)
            fig.update_layout(showlegend=False,
                yaxis_title=f"Avg {nl.get('horizon_days',6)}-day TTF return (%)")
            st.plotly_chart(fig, width="stretch", config=CHART)
            sig_label = "✅ Statistically significant" if nl.get("significant") else f"p = {nl.get('p_value',1):.3f} (not significant)"
            st.markdown(f"**Asymmetry ratio:** {ar:.2f}×  ·  {sig_label}")
            st.caption(nl.get("interpretation",""))

    with c2:
        scard("Available Cross-Market Signal Strength",
              "Runs on the ENTSO-E power markets present in the dataset. "
              "This is a validation layer, not an extra fitted trading signal.")
        cc = stats.get("cross_country", pd.DataFrame())
        if not cc.empty:
            cc5 = cc[cc["lag_days"]==5]
            if cc5.empty:
                cc5 = cc[cc["lag_days"]==cc["lag_days"].min()]
            if not cc5.empty:
                fig = px.bar(cc5, x="country", y="f_statistic",
                    color="significant",
                    color_discrete_map={True: C["green"], False: C["gold"]},
                    text="f_statistic",
                    labels={"f_statistic":"F-statistic (Granger)","country":"Country"})
                fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
                base_fig(fig, 300)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, width="stretch", config=CHART)
                for _, r in cc5.iterrows():
                    sig = "✅" if r["significant"] else "❌"
                    st.markdown(
                        f"**{r['country']}** {sig} &nbsp;F={r['f_statistic']:.2f} "
                        f"raw p={r['p_value']:.4f} &nbsp;FDR p={r['p_value_fdr']:.4f} "
                        f"&nbsp;{r['description']}")

    # Regime stats table
    ra_stats = stats.get("regime",{}).get("signal_stats", pd.DataFrame())
    if not ra_stats.empty:
        scard("Signal Properties by Regime")
        st.dataframe(
            ra_stats.style.format({c: "{:+.3f}" for c in ra_stats.select_dtypes("float").columns}),
            width="stretch")


# ══════════════════════════════════════════════════════════════
# TAB 4 — STORAGE
# ══════════════════════════════════════════════════════════════
def tab_storage(data):
    master  = data["master"]
    signals = data["signals"]
    status  = data.get("status", {})
    stor_real = status.get("storage","?") == "real"

    hero("Physical Market Data · GIE AGSI+",
         "🗄️ European Gas Storage",
         "Daily European aggregate gas storage vs. a historical seasonal baseline. "
         f"The primary physical signal ({weight_label('storage_deviation')}). "
         "Below-seasonal storage is interpreted as physical scarcity and upward TTF pressure.")

    if "storage_pct" not in master.columns:
        st.warning("Storage data not available."); return

    stor = master["storage_pct"].dropna()
    sea = master.get("seasonal_avg", stor.groupby(stor.index.dayofyear).transform("mean"))
    sea = sea.reindex(stor.index).astype(float)
    sdi_now = float(signals["sdi"].iloc[-1]) if len(signals) else 0.0
    latest_s= float(stor.iloc[-1]*100) if len(stor) else 0.0

    # Status pill
    if stor_real:
        st.markdown(
            f"<span class='badge' style='background:{C['green']}20;"
            f"color:{C['green']};border:1px solid {C['green']}40;'>"
            f"🟢 REAL GIE AGSI+ DATA — {len(stor):,} daily observations</span>",
            unsafe_allow_html=True)
    else:
        st.markdown(
            f"<span class='badge' style='background:{C['gold']}20;"
            f"color:{C['gold']};border:1px solid {C['gold']}40;'>"
            f"⚪ Synthetic fallback — set GIE_API_KEY for live AGSI+ data</span>",
            unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([2.6, 1])

    with c1:
        scard("Storage Fill vs. Historical Seasonal Baseline")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=stor.index, y=(sea+0.10)*100, mode="lines",
            fill=None, line=dict(width=0,color=C["teal"]), showlegend=False))
        fig.add_trace(go.Scatter(
            x=stor.index, y=(sea-0.10)*100, mode="lines",
            fill="tonexty", fillcolor=hex_to_rgba(C["teal_lt"], 0.25),
            line=dict(width=0), name="±10% Normal Band"))
        fig.add_trace(go.Scatter(
            x=stor.index, y=sea*100, mode="lines",
            name="5-Yr Seasonal Avg",
            line=dict(color=C["teal"], width=1.5, dash="dash")))
        fig.add_trace(go.Scatter(
            x=stor.index, y=stor*100, mode="lines",
            name="Actual Fill (%)",
            line=dict(color=C["ink"], width=2.2)))
        vlines(fig)
        base_fig(fig, 360)
        fig.update_yaxes(title_text="Storage Fill (%)")
        st.plotly_chart(fig, width="stretch", config=CHART)
        event_caption()

    with c2:
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=latest_s,
            title={"text":"Current Fill (%)", "font":{"size":13,"color":C["ink"]}},
            number={"font":{"color":C["teal"],"size":42}},
            gauge={
                "axis":{"range":[0,100],"tickcolor":C["muted"]},
                "bar":{"color":C["teal"]},
                "bgcolor":"rgba(255,255,255,0)",
                "steps":[
                    {"range":[0,35],  "color":"rgba(166,66,58,0.12)"},
                    {"range":[35,65], "color":"rgba(185,106,53,0.10)"},
                    {"range":[65,100],"color":"rgba(35,122,87,0.10)"},
                ],
                "threshold":{
                    "line":{"color":C["ink"],"width":3},
                    "thickness":0.80, "value":70},
            }))
        fig2.update_layout(
            height=240, margin=dict(l=10,r=10,t=40,b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, width="stretch", config=CHART)

        sdi_c = C["red"] if sdi_now > 0.5 else (C["green"] if sdi_now < -0.5 else C["teal"])
        st.markdown(
            f"<div style='text-align:center;padding:.6rem;'>"
            f"<div style='font-size:.7rem;font-weight:800;text-transform:uppercase;"
            f"letter-spacing:.10em;color:#667085;'>SDI Signal (σ)</div>"
            f"<div style='font-size:2rem;font-weight:800;color:{sdi_c};'>{sdi_now:+.2f}</div>"
            f"<div style='font-size:.75rem;color:#667085;'>Positive = bullish TTF</div>"
            f"</div>", unsafe_allow_html=True)

        scard("Regime Distribution")
        sig = data["signals"]
        if not sig.empty:
            rc = sig["regime"].value_counts()
            for r, n in rc.items():
                bc = REGIME_C.get(r, C["teal"])
                pct = n / len(sig)
                st.markdown(
                    f"<div style='margin-bottom:.4rem;'>"
                    f"<span style='font-size:.8rem;font-weight:700;color:{bc};'>{r}</span>"
                    f"<span style='float:right;font-size:.8rem;color:#667085;'>{n:,}d · {pct:.0%}</span>"
                    f"<div style='height:6px;border-radius:3px;background:#E2D7C7;margin-top:3px;'>"
                    f"<div style='height:6px;border-radius:3px;background:{bc};width:{pct*100:.0f}%;'></div>"
                    f"</div></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 5 — SPARK SPREAD
# ══════════════════════════════════════════════════════════════
def tab_spark(data):
    css_raw = data.get("spark_spread", pd.Series(dtype=float))
    css     = css_raw.dropna() if not css_raw.empty else pd.Series(dtype=float)

    hero("Cross-Market Economics · Gas · Power · Carbon",
         "🔥 Clean Spark Spread",
         "CSS = Power Price − 2.0 × Gas Price − 0.202 × Carbon Price. "
         "European convention: heat rate 2.0 MWh_gas/MWh_elec (≈50% CCGT efficiency). "
         "Measures the profitability of gas-fired generation — the fundamental link "
         "between TTF gas, German power, and EU ETS carbon markets.")

    if css.empty:
        st.warning("Spark spread unavailable — requires power, TTF gas, and EUA carbon prices.")
        return

    c1,c2,c3,c4 = st.columns(4)
    for col_obj, lbl, val, sub in [
        (c1, "Current",       f"{float(css.iloc[-1]):+.1f} €/MWh", str(css.index[-1].date())),
        (c2, "7-Day Average", f"{float(css.iloc[-7:].mean()):+.1f} €/MWh", "Rolling"),
        (c3, "Crisis Peak",   f"{float(css.min()):+.0f} €/MWh",    "Most negative"),
        (c4, "% Profitable",  f"{(css>0).mean():.0%}",             "of history"),
    ]:
        with col_obj:
            kpi(lbl, val, sub)

    st.markdown("---")

    scard("Clean Spark Spread History — Germany (€/MWh)",
          "Green = gas generation profitable (drives gas demand). "
          "Red = gas plants off-merit (reduces gas demand).")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=css.index, y=css.clip(lower=0),
        name="Profitable (gas on)",
        fill="tozeroy", fillcolor=hex_to_rgba(C["green"], 0.16),
        line=dict(color=C["green"], width=0.8)))
    fig.add_trace(go.Scatter(
        x=css.index, y=css.clip(upper=0),
        name="Off-merit (gas off)",
        fill="tozeroy", fillcolor=hex_to_rgba(C["red"], 0.13),
        line=dict(color=C["red"], width=0.8)))
    fig.add_hline(y=0, line_dash="dash", line_color=C["muted"], opacity=0.5)
    vlines(fig)
    base_fig(fig, 360)
    fig.update_yaxes(title_text="€/MWh")
    st.plotly_chart(fig, width="stretch", config=CHART)
    event_caption()

    st.markdown("---")
    st.markdown("### Period Summary")
    pc = st.columns(3)
    for col_obj, (lbl, s, e, accent) in zip(pc, [
        ("Pre-Crisis\n(2018–Aug 2021)",  "2018-01-01","2021-08-31", C["teal"]),
        ("Crisis\n(Sep 2021–Mar 2023)",  "2021-09-01","2023-03-31", C["red"]),
        ("Post-Crisis\n(Apr 2023–2024)", "2023-04-01","2024-12-31", C["green"]),
    ]):
        period = css.loc[s:e].dropna()
        if len(period) <= 5:
            col_obj.markdown(
                f"<div class='scard' style='border-left:4px solid {accent};'>"
                f"<div class='stitle'>{lbl}</div>"
                f"<div style='font-size:1.2rem;font-weight:800;color:#667085;"
                f"margin:.45rem 0;'>Unavailable</div>"
                f"<div class='scopy'>No real EUA carbon coverage in this window</div>"
                f"</div>", unsafe_allow_html=True)
            continue
        mean = float(period.mean())
        pct_p = (period > 0).mean()
        mean_col = "#237A57" if mean > 0 else "#A6423A"
        col_obj.markdown(
            f"<div class='scard' style='border-left:4px solid {accent};'>"
            f"<div class='stitle'>{lbl}</div>"
            f"<div style='font-size:1.5rem;font-weight:800;"
            f"color:{mean_col};margin:.3rem 0;'>"
            f"{mean:+.1f} €/MWh</div>"
            f"<div class='scopy'>{pct_p:.0%} of days profitable</div>"
            f"</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 6 — METHODOLOGY
# ══════════════════════════════════════════════════════════════
def tab_method():
    hero("Research Design · Methodology",
         "📚 Physical-Financial Lead-Lag",
         "Complete documentation of the hypothesis, signal construction, "
         "statistical tests, and backtest framework.")

    c1, c2 = st.columns(2)
    with c1:
        scard("Hypothesis")
        st.markdown("""
Physical commodity market participants act on supply/demand data **before**
that information is fully priced into futures markets. A utility filling gas
storage, an LNG terminal diverting a cargo, or a grid operator responding to
a cold snap — all act on physical information that flows into TTF prices with
a measurable lag.

**This system measures that lag empirically.**

The project tests this with Granger causality, regime analysis, forward-return
response tests, stationarity checks, and a walk-forward backtest. The forward
return horizon is fixed at 7 days before running the Granger tests, so the
target window is not chosen from the in-sample "best lag".
        """)

        scard("Four Physical Signals")
        st.markdown("""
| Signal | Source | Weight | Lag |
|--------|---------|--------|-----|
| Storage Deviation | GIE AGSI+ | **85%** | Weekly horizon |
| LNG Surprise | GIE ALSI | **5%** | 1-3 days |
| Heating Demand | Open-Meteo | **5%** | 1-2 days |
| Renewable Gap | SMARD / ENTSO-E | **5%** | Same day |

Each signal is Z-normalised against its 252-day rolling mean/std. Storage and
weather seasonal baselines are built from historical observations only to avoid
look-ahead bias. The 85% storage weight is deliberate and disclosed: the
composite is storage-led, while LNG, weather, and renewables provide secondary
physical context.
        """)

    with c2:
        scard("Walk-Forward Backtest")
        st.markdown("""
**Fixed 7-Day Holding Period** — a pre-specified weekly horizon, not tuned to
the current Granger table.

| Training Window | Test Year |
|---|---:|
| 2018-2019 | 2020 |
| 2018-2020 | 2021 |
| 2018-2021 | 2022 energy crisis |
| 2018-2022 | 2023 |
| 2018-2023 | 2024 |

Entry: |composite| > 1.50σ  
Exit: after exactly 7 trading days  
Max concurrent positions: 3  
Transaction costs: 0.1% per trade  
Position cap: 2% portfolio risk  
        """)

        scard("Data Sources")
        st.markdown("""
| Source | Data | Status |
|--------|------|--------|
| GIE AGSI+ | EU gas storage daily | 🟢 Real |
| GIE ALSI | LNG terminal send-out | 🟢 Real |
| SMARD | DE power + wind/solar | 🟢 Real |
| Open-Meteo | Temperature, HDD | 🟢 Real |
| Yahoo Finance | TTF gas, EUA carbon | 🟢 Real |
| ENTSO-E | DE/FR/NL/BE/IT day-ahead power | 🟢 Real |

Registration for all free sources: agsi.gie.eu · smard.de · transparency.entsoe.eu
        """)


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    with st.spinner("Loading precomputed research outputs…"):
        try:
            data = load_all()
        except Exception as e:
            st.error(f"Failed to load: {e}")
            with st.expander("Error details"):
                st.code(traceback.format_exc())
            st.stop()

    sidebar(data)

    hero("European Energy Markets · Physical Intelligence",
         "⚡ European Energy Signal System",
         "Physical commodity market intelligence for European natural gas (TTF). "
         "Gas storage deviations, LNG flows, temperature demand, and renewable generation "
         "are combined into a transparent research signal and tested against TTF price changes. "
         "Saved real-data snapshot 2018–2024 · walk-forward backtest 2020–2024.")

    t0,t1,t2,t3,t4,t5 = st.tabs([
        "📡 Live Signals",
        "📈 Backtest",
        "🔬 Analysis",
        "🗄️ Storage",
        "🔥 Spark Spread",
        "📚 Methodology",
    ])

    with t0: tab_signals(data)
    with t1: tab_backtest(data)
    with t2: tab_analysis(data)
    with t3: tab_storage(data)
    with t4: tab_spark(data)
    with t5: tab_method()

    st.markdown("---")
    st.caption(
        "Data: GIE AGSI+/ALSI (gas storage & LNG) · ENTSO-E (power) · "
        "SMARD/Bundesnetzagentur (renewables) · Open-Meteo (weather) · Yahoo Finance (TTF, EUA). "
        "Research project — not financial advice."
    )


if __name__ == "__main__":
    main()
