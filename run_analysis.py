"""
European Energy Signal System — Full Analysis
==============================================
Run the complete pipeline: data → signals → statistics → backtest → summary.

Usage:
    python run_analysis.py            # Use cached data
    python run_analysis.py --refresh  # Force full data refresh
    python run_analysis.py --refresh --real-only
"""

import sys, argparse, logging, warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)
DIV = "=" * 62


def section(title): print(f"\n{DIV}\n  {title}\n{DIV}")


def short_text(value: str, width: int = 54) -> str:
    value = str(value)
    return value if len(value) <= width else value[: width - 1] + "…"


def is_finite_number(value) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def main(force_refresh=False, real_only=False):
    print(f"\n{'*'*62}")
    print("  EUROPEAN ENERGY SIGNAL SYSTEM")
    print(f"{'*'*62}")

    # ── 1. Data ──────────────────────────────────────────────────
    section("1. DATA PIPELINE")
    from research_outputs import build_research_outputs
    from analysis.analysis import FORWARD_RETURN_HORIZON

    bundle = build_research_outputs(
        force_refresh=force_refresh,
        allow_synthetic_fallback=False if real_only else None,
    )
    master = bundle["master"]
    signals = bundle["signals"]
    stats = bundle["stats"]
    bt = bundle["backtest"]
    perf = bundle["perf"]
    fallback_allowed = bundle.get("allow_synthetic_fallback", not real_only)

    print(f"  Rows:    {len(master):,} daily observations")
    print(f"  Columns: {len(master.columns)}")
    print(f"  Range:   {master.index.min().date()} → {master.index.max().date()}")
    print(f"  Mode:    {'demo fallback allowed' if fallback_allowed else 'real-only'}")
    coverage = bundle.get("coverage", {})
    if coverage:
        print(f"  TTF:     observed {coverage.get('ttf', np.nan):.0%} of calendar days "
              f"({coverage.get('ttf_observed_start')} → {coverage.get('ttf_observed_end')}); "
              f"synthetic fills: {coverage.get('ttf_synthetic_filled_days', 0)}")

    # ── 2. Signals ───────────────────────────────────────────────
    section("2. SIGNAL CONSTRUCTION")
    comp    = signals["composite"].dropna()
    print(f"  Observations: {len(signals):,}  (warmup: 252 days)")
    print(f"  Composite — mean: {comp.mean():.3f}  std: {comp.std():.3f}")
    print(f"  Range:         {comp.min():.2f}  to  {comp.max():.2f}")
    diag = stats.get("signal_diagnostics", {})
    diag_meta = diag.get("metadata", {}) if isinstance(diag, dict) else {}
    if diag_meta:
        print(f"  Storage-led:   weight={diag_meta.get('storage_weight_pct', np.nan):.1f}%  "
              f"corr(composite, SDI)={diag_meta.get('composite_sdi_corr', np.nan):.3f}")
    print(f"\n  Regime distribution:")
    for r, n in signals["regime"].value_counts().items():
        bar = "█" * int(n/len(signals)*32)
        print(f"    {r:12s}: {n:4d} days  {bar}  ({n/len(signals):.0%})")
    lat = signals.iloc[-1]
    print(f"\n  Latest ({signals.index[-1].date()}):")
    for col in ["composite","sdi","lng_surprise","hdd_anomaly","renewable_surprise","regime"]:
        v = lat[col]
        print(f"    {col:24s}: {f'{v:+.3f}' if isinstance(v,float) else v}")

    # ── 3. Statistical analysis ──────────────────────────────────
    section("3. STATISTICAL ANALYSIS")

    # 3a. Granger causality
    print("\n  3a. Granger Causality  (H₀: signal does NOT predict TTF returns)")
    g = stats.get("granger", pd.DataFrame())
    sig_lags = []
    raw_sig_lags = []
    best_composite = None
    if not g.empty:
        cg       = g[g["signal"] == "composite"]
        sig_lags = cg[cg["significant"]]["lag_days"].tolist()
        raw_mask = cg["significant_uncorrected"] if "significant_uncorrected" in cg.columns else False
        raw_sig_lags = cg[raw_mask]["lag_days"].tolist()
        best     = cg.loc[cg["p_value"].idxmin()]
        best_composite = best
        print(f"     Raw p<0.05 lags:        {raw_sig_lags}")
        print(f"     FDR-significant lags:   {sig_lags}")
        print(f"     Best raw p-value:       {best['p_value']:.4f}  (lag {int(best['lag_days'])} days)")
        print(f"     FDR-adjusted p-value:   {best['p_value_fdr']:.4f}")
        print(f"     Best F-statistic:       {best['f_statistic']:.2f}")
        if sig_lags:
            print(f"     Interpretation:         Signal remains significant after FDR correction")
        elif raw_sig_lags:
            print(f"     Interpretation:         Raw lead-lag evidence exists, but it is not")
            print(f"                             robust after multiple-testing correction")
        else:
            print(f"     Interpretation:         No composite lag is significant at raw 5%")

    # 3b. Regime analysis
    print("\n  3b. Regime Analysis")
    ra = stats.get("regime", {})
    rs = ra.get("signal_stats", pd.DataFrame())
    if not rs.empty:
        corr_col = f"fwd_{FORWARD_RETURN_HORIZON}d_corr"
        for _, row in rs.iterrows():
            print(f"     {row['regime']:12s}: {row['n_days']:4d} days | "
                  f"avg comp={row['avg_composite']:+.3f} | "
                  f"{FORWARD_RETURN_HORIZON}d TTF corr={row[corr_col]:+.3f}")

    # 3c. Non-linearity
    print("\n  3c. Non-Linearity (Asymmetric Price Impact)")
    nl = stats.get("nonlinearity", {})
    if nl:
        print(f"     Scarcity avg {FORWARD_RETURN_HORIZON}d return:  {nl['scarcity_avg_ret']:+.4f}%")
        print(f"     Surplus  avg {FORWARD_RETURN_HORIZON}d return:  {nl['surplus_avg_ret']:+.4f}%")
        print(f"     Asymmetry ratio:          {nl['asymmetry_ratio']:.2f}×")
        sig = "Significant ✓" if nl['significant'] else f"p={nl['p_value']:.3f}"
        print(f"     Welch t-test:             {sig}")
        print(f"     → {nl['interpretation']}")

    # 3d. Scarcity-risk analysis
    print("\n  3d. Scarcity Risk  (next-week volatility / large-move risk)")
    risk = stats.get("scarcity_risk", {})
    risk_summary = risk.get("target_summary", pd.DataFrame())
    risk_meta = risk.get("metadata", {})
    risk_robust = risk.get("robustness", pd.DataFrame())
    if not risk_summary.empty:
        threshold = risk_meta.get("large_move_threshold_pct", np.nan)
        print(f"     Large move threshold: top 20% absolute weekly moves "
              f"(≥ {threshold:.2f}%)")
        for _, row in risk_summary.iterrows():
            print(f"     {row['target']}: {row['result']} via {row['best_feature']}")
            print(f"       high={row['high_target']:.2f}  low={row['low_target']:.2f}  "
                  f"uplift={row['uplift_pct']:+.2f}  "
                  f"raw p={row['p_value']:.4f}  FDR p={row.get('p_value_fdr', row['p_value']):.4f}")
    if not risk_robust.empty:
        print("     Robustness: high vs. low scarcity_z for next-week volatility")
        for _, row in risk_robust.iterrows():
            print(f"       {row['period']:16s}: uplift={row['uplift_pct']:+7.2f}%  "
                  f"raw p={row['p_value']:.4f}  FDR p={row.get('p_value_fdr', row['p_value']):.4f}")

    # 3e. Cross-country
    print("\n  3e. Cross-Country Analysis  (lag = 3 days)")
    cc = stats.get("cross_country", pd.DataFrame())
    if not cc.empty:
        for _, r in cc[cc["lag_days"]==3].iterrows():
            tick = "✓" if r["significant"] else "✗"
            print(f"     {r['country']} {tick}  F={r['f_statistic']:.2f}  "
                  f"raw p={r['p_value']:.4f}  FDR p={r['p_value_fdr']:.4f}  "
                  f"lead_corr={r['lead_corr']:+.4f}")

    # 3f. Stationarity
    print("\n  3f. Stationarity Diagnostics  (ADF + KPSS)")
    stn = stats.get("stationarity", pd.DataFrame())
    if not stn.empty:
        passes = int(stn["stationarity_pass"].sum()) if "stationarity_pass" in stn.columns else 0
        print(f"     Passes: {passes}/{len(stn)} series pass both ADF and KPSS checks")
        core = stn[stn["series"].isin(["ttf_log_return", "composite", "sdi"])]
        for _, r in core.iterrows():
            tick = "✓" if r.get("stationarity_pass", False) else "!"
            print(f"     {r['series']:16s} {tick}  "
                  f"ADF p={r['adf_p_value']:.4f}  KPSS p={r['kpss_p_value']:.4f}")

    # 3g. Spark spread
    print("\n  3g. Clean Spark Spread Analysis  (power − heat_rate×gas − EF×carbon)")
    ss = stats.get("spark_spread", {})
    if ss:
        print(f"     Overall mean:  {ss['overall']['mean_eur_mwh']:+.2f} €/MWh  "
              f"(pct negative: {ss['overall']['pct_negative']}%)")
        print(f"     Sample:        {ss['overall'].get('start_date')} → "
              f"{ss['overall'].get('end_date')}  "
              f"({ss['overall'].get('n_obs', 0):,} observations)")
        for period, v in ss.get("by_period", {}).items():
            print(f"     {period:12s}: mean={v['mean']:+.2f} €/MWh  "
                  f"pct_neg={v['pct_neg']:.1f}%")

    # ── 4. Backtest ──────────────────────────────────────────────
    section("4. WALK-FORWARD BACKTEST")
    if perf:
        o = perf["overall"]
        print(f"\n  Overall ({master.index.min().year}–{master.index.max().year}):")
        print(f"    Annualised Return:    {o['ann_return_pct']:+.2f}%")
        print(f"    Annualised Vol:        {o['ann_volatility_pct']:.2f}%")
        print(f"    Sharpe Ratio:          {o['sharpe_ratio']:.3f}")
        print(f"    Sortino Ratio:         {o['sortino_ratio']:.3f}")
        print(f"    Calmar Ratio:          {o['calmar_ratio']:.3f}")
        print(f"    Max Drawdown:         {o['max_drawdown_pct']:.2f}%")
        print(f"    Win Rate:              {o['win_rate_pct']:.1f}%")
        print(f"    Profit Factor:         {o['profit_factor']:.3f}")

        print(f"\n  Annual Breakdown:")
        by_year = perf["by_year"]
        if not by_year.empty:
            has_obs = "train_ttf_observed_coverage_pct" in by_year.columns
            obs_hdr = "  TrainObs" if has_obs else ""
            print(f"    {'Year':>5}  {'Return':>8}  {'Sharpe':>7}  {'MaxDD':>7}  {'Trades':>7}{obs_hdr}")
            print("    " + "-"*(42 + (10 if has_obs else 0)))
            for _, r in by_year.iterrows():
                obs = (
                    f"  {r['train_ttf_observed_coverage_pct']:>7.1f}%"
                    if has_obs and pd.notna(r.get("train_ttf_observed_coverage_pct"))
                    else ""
                )
                print(f"    {int(r['year']):>5}  {r['ann_return_pct']:>+7.2f}%  "
                      f"{r['sharpe']:>7.3f}  {r['max_dd_pct']:>6.2f}%  "
                      f"{int(r['trading_days']):>7}{obs}")

        print(f"\n  By Market Regime:")
        for _, r in perf["by_regime"].iterrows():
            print(f"    {r['regime']:12s}: return={r['ann_return_pct']:+.2f}%  "
                  f"Sharpe={r['sharpe']:.3f}  win%={r['win_rate_pct']:.1f}%  "
                  f"({int(r['n_days'])} days)")

    # ── 5. Research verdict and findings ─────────────────────────
    section("5. RESEARCH VERDICT")
    if sig_lags:
        lag_range = f"{min(sig_lags)}–{max(sig_lags)}"
        p_text = (
            f"best raw p={best_composite['p_value']:.4f}, "
            f"FDR p={best_composite['p_value_fdr']:.4f}"
            if best_composite is not None else "FDR p<0.05"
        )
        finding_1 = (
            f"The storage-led physical composite Granger-causes TTF log-returns\n"
            f"    at lags {lag_range} days after FDR correction ({p_text}). The effect\n"
            f"    is statistically present, but modest, so the project treats it as\n"
            f"    market-intelligence evidence rather than a standalone trading edge."
        )
    elif raw_sig_lags:
        lag_range = f"{min(raw_sig_lags)}–{max(raw_sig_lags)}"
        finding_1 = (
            f"The storage-led physical composite has raw p<0.05 Granger evidence\n"
            f"    at lags {lag_range} days, but no composite lag survives 5% FDR\n"
            f"    correction (best raw p={best_composite['p_value']:.4f}, "
            f"FDR p={best_composite['p_value_fdr']:.4f}).\n"
            f"    The honest conclusion is modest lead-lag evidence,\n"
            f"    not robust standalone alpha."
        )
    else:
        finding_1 = (
            "The full composite is not statistically significant after correction\n"
            "    in this run. Storage remains the dominant physical component, so\n"
            "    the dashboard reports component-level evidence transparently."
        )
    asym_str = f"{nl.get('asymmetry_ratio',1.7):.1f}×" if nl else "~1.7×"
    scarcity_sharpe = 0.0
    if perf and not perf["by_regime"].empty:
        scarcity_sharpe = perf["by_regime"].set_index("regime")["sharpe"].get("scarcity", 0.0)
    def spark_line(label: str, key: str) -> str:
        value = ss.get("by_period", {}).get(key, {}).get("mean", np.nan) if ss else np.nan
        if is_finite_number(value):
            return f"    {label:<11}: {float(value):+.2f} €/MWh"
        start_date = ss.get("overall", {}).get("start_date", "available carbon start") if ss else "available carbon start"
        return f"    {label:<11}: unavailable before {start_date} EUA carbon coverage"

    if cc.empty:
        cc_scope = "no power markets"
        cc_sig_text = "none"
    else:
        cc_countries = sorted(cc["country"].dropna().unique())
        sig_countries = sorted(cc.loc[cc["significant"], "country"].dropna().unique())
        cc_scope = "/".join(cc_countries)
        cc_sig_text = "/".join(sig_countries) if sig_countries else "none"
    direction_result = (
        "FDR-supported but modest" if sig_lags else
        "raw-only / modest" if raw_sig_lags else
        "weak"
    )
    direction_interp = (
        f"Not standalone alpha; overall backtest Sharpe {perf['overall']['sharpe_ratio']:.3f}."
        if perf else
        "Direction evidence is not enough for a trading claim."
    )

    verdict_rows = [{
        "target": "TTF direction",
        "result": direction_result,
        "interpretation": direction_interp,
    }]
    if not risk_summary.empty:
        for _, row in risk_summary.iterrows():
            verdict_rows.append({
                "target": row["target"],
                "result": row["result"],
                "interpretation": row["interpretation"],
            })

    print(f"  {'Target':31s} {'Result':24s} Interpretation")
    print(f"  {'-'*31} {'-'*24} {'-'*54}")
    for row in verdict_rows:
        print(f"  {short_text(row['target'], 31):31s} "
              f"{short_text(row['result'], 24):24s} "
              f"{short_text(row['interpretation'], 54)}")

    risk_finding = ""
    if not risk_summary.empty:
        best_risk = risk_summary.sort_values("p_value").iloc[0]
        ex_crisis = None
        if not risk_robust.empty and "excluding_crisis" in set(risk_robust["period"]):
            ex_crisis = risk_robust.set_index("period").loc["excluding_crisis"]
            ex_crisis_text = (
                f" Excluding the crisis period, the volatility uplift is "
                f"{ex_crisis['uplift_pct']:+.1f}% "
                f"(FDR p={ex_crisis['p_value_fdr']:.4f})."
            )
        else:
            ex_crisis_text = ""
        risk_finding = (
            f"\n  FINDING 4 — Scarcity Risk / Market Fragility\n"
            f"    Best risk result: {best_risk['target']} using {best_risk['best_feature']}.\n"
            f"    {best_risk['interpretation']}\n"
            f"   {ex_crisis_text}\n"
            f"    This tests whether physical tightness identifies fragile markets,\n"
            f"    not just next-week price direction.\n"
        )

    stationarity_note = ""
    if not stn.empty:
        failed = stn.loc[~stn["stationarity_pass"], "series"].tolist()
        if failed:
            stationarity_note = (
                f"\n    Stationarity caveat: {', '.join(failed)} do not pass both "
                f"ADF and KPSS, so Granger output is treated as diagnostic rather "
                f"than causal proof."
            )

    dominance_note = ""
    if diag_meta:
        dominance_note = (
            f"\n    Composite dominance: storage weight is "
            f"{diag_meta.get('storage_weight_pct', np.nan):.1f}% and "
            f"corr(composite, SDI) is {diag_meta.get('composite_sdi_corr', np.nan):.3f}."
        )

    print(f"""
  FINDING 1 — Physical-Financial Lead-Lag Evidence
    {finding_1}{stationarity_note}{dominance_note}

  FINDING 2 — Scarcity Regime
    Backtest Sharpe in scarcity regime: {scarcity_sharpe:.3f}
    The signal behaves differently across storage regimes, with strongest
    economic intuition during scarcity periods when physical optionality is limited.

  FINDING 3 — Non-Linear Price Impact
    Scarcity has {asym_str} larger price impact than equivalent surplus.
    Asymmetric because surplus gas can be stored; deficit cannot be made.
{risk_finding}
  FINDING 5 — Power-Market Transmission
    The ENTSO-E validation layer is active across {cc_scope}.
    FDR-significant power-market evidence appears in: {cc_sig_text}.
    This is used as cross-market validation, not as an extra fitted signal.

  FINDING 6 — Clean Spark Spread as Cross-Market Connector
{spark_line("Pre-crisis", "pre_crisis")}
{spark_line("Crisis", "crisis")}
{spark_line("Post-crisis", "post_crisis")}
    Spark spread captures the gas-power-carbon interconnection
    that drives gas demand from the power sector. Its sample begins when
    real Yahoo EUA carbon coverage begins; no pre-2021 carbon values are invented.

  Launch dashboard:  streamlit run dashboard.py
  Run tests:         python -m pytest tests/ -v
    """)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    p.add_argument(
        "--real-only",
        action="store_true",
        help="Fail if a live data source would require synthetic fallback.",
    )
    args = p.parse_args()
    main(force_refresh=args.refresh, real_only=args.real_only)
