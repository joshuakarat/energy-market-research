"""
Statistical Analysis Engine
============================
Tests the physical-financial lead-lag hypothesis using four methods.
Forward-return tests use a pre-specified weekly horizon. The horizon is not
selected from the in-sample Granger table, which avoids a mild circularity where
the "best" lag determines the subsequent target definition.
"""

import pandas as pd
import numpy as np
import warnings
import logging
from typing import Dict, Optional
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

try:
    from config import FORWARD_RETURN_HORIZON
except Exception:
    FORWARD_RETURN_HORIZON = 7

# Backwards-compatible alias used by older tests/imports. Despite the legacy
# name, this is a fixed ex-ante research horizon, not an in-sample optimal lag.
OPTIMAL_LAG = FORWARD_RETURN_HORIZON
ALPHA = 0.05
SCARCITY_RISK_HORIZON = 7
LARGE_MOVE_QUANTILE = 0.80


def run_granger_tests(master: pd.DataFrame,
                       signals: pd.DataFrame,
                       max_lag: int = 10) -> pd.DataFrame:
    """
    Granger causality: do physical signals predict TTF log-returns?
    H₀: signal does NOT Granger-cause TTF price changes at lag k.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    ttf_col = _get_ttf_col(master)
    if ttf_col is None:
        return pd.DataFrame()

    rows = []
    for sig_name in ["composite","sdi","lng_surprise","hdd_anomaly","renewable_surprise"]:
        if sig_name not in signals.columns:
            continue
        data = pd.DataFrame({
            "ttf":    master[ttf_col],
            "signal": signals[sig_name],
        }).dropna()
        if len(data) < max_lag * 10:
            continue
        try:
            res = grangercausalitytests(data[["ttf","signal"]], maxlag=max_lag, verbose=False)
            for lag in range(1, max_lag + 1):
                f = res[lag][0]["ssr_ftest"][0]
                p = res[lag][0]["ssr_ftest"][1]
                rows.append({
                    "signal":                  sig_name,
                    "lag_days":                lag,
                    "f_statistic":             round(f, 4),
                    "p_value":                 round(p, 4),
                    "p_value_raw":             round(p, 4),
                    "significant_uncorrected": p < ALPHA,
                })
        except Exception as e:
            logger.debug(f"Granger failed ({sig_name}): {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = _add_fdr_columns(df, group_cols=None)
        summary = (df[df["significant"]]
                   .groupby("signal")["lag_days"]
                   .agg(first_sig_lag="min", n_sig_lags="count"))
        if summary.empty:
            logger.info("Granger — no FDR-significant lags at 5%")
        else:
            logger.info(f"Granger — FDR-significant lags:\n{summary.to_string()}")
    return df


def run_regime_analysis(master: pd.DataFrame,
                         signals: pd.DataFrame) -> Dict:
    """
    Compare predictive power across scarcity / normal / oversupply regimes.
    Uses the pre-specified weekly forward-return horizon.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    ttf_col = _get_ttf_col(master)
    if ttf_col is None:
        return {}

    data = pd.DataFrame({
        "ttf":       master[ttf_col],
        f"fwd_{FORWARD_RETURN_HORIZON}d_return": _forward_cumulative_return(master, FORWARD_RETURN_HORIZON),
        "composite": signals["composite"],
        "regime":    signals["regime"],
    }).dropna()

    granger_rows, stats_rows, resp_rows = [], [], []
    fwd_col = f"fwd_{FORWARD_RETURN_HORIZON}d_return"

    for regime in ["scarcity","normal","oversupply"]:
        sub = data[data["regime"] == regime]
        if len(sub) < 50:
            continue

        corr = sub["composite"].corr(sub[fwd_col])
        stats_rows.append({
            "regime":              regime,
            "n_days":              len(sub),
            "avg_composite":       round(sub["composite"].mean(), 3),
            "avg_ttf_return":      round(sub["ttf"].mean() * 100, 4),
            f"fwd_{FORWARD_RETURN_HORIZON}d_corr": round(corr, 3),
        })

        for lag in [3, 5, 7]:
            if len(sub) < lag * 8:
                continue
            try:
                res = grangercausalitytests(sub[["ttf","composite"]],
                                             maxlag=lag, verbose=False)
                f = res[lag][0]["ssr_ftest"][0]
                p = res[lag][0]["ssr_ftest"][1]
                granger_rows.append({
                    "regime": regime, "lag_days": lag,
                    "f_statistic": round(f,4),
                    "p_value": round(p,4),
                    "p_value_raw": round(p,4),
                    "significant_uncorrected": p < ALPHA,
                })
            except Exception:
                pass

        # Price response by signal quintile
        sub2 = sub.dropna(subset=[fwd_col]).copy()
        try:
            sub2["quintile"] = pd.qcut(sub2["composite"], q=5,
                                        labels=["Q1","Q2","Q3","Q4","Q5"],
                                        duplicates="drop")
            for q in ["Q1","Q2","Q3","Q4","Q5"]:
                qsub = sub2[sub2["quintile"] == q]
                if len(qsub) < 5:
                    continue
                t = stats.ttest_1samp(qsub[fwd_col].dropna(), 0)
                resp_rows.append({
                    "regime": regime, "quintile": q, "n": len(qsub),
                    f"avg_{FORWARD_RETURN_HORIZON}d_return_pct": round(qsub[fwd_col].mean()*100, 4),
                    "t_stat": round(t.statistic, 3),
                    "p_value": round(t.pvalue, 4),
                    "significant": t.pvalue < ALPHA,
                })
        except Exception:
            pass

    granger_df = pd.DataFrame(granger_rows)
    if not granger_df.empty:
        granger_df = _add_fdr_columns(granger_df, group_cols=None)

    logger.info(f"Regime analysis:\n{pd.DataFrame(stats_rows).to_string()}")
    return {
        "granger_by_regime": granger_df,
        "signal_stats":      pd.DataFrame(stats_rows),
        "price_response":    pd.DataFrame(resp_rows),
    }


def run_cross_country_analysis(master: pd.DataFrame,
                                signals: pd.DataFrame) -> pd.DataFrame:
    """
    Signal predictive power across available ENTSO-E power markets.

    The test is deliberately used as cross-market validation rather than as a
    new trading rule: if gas scarcity is economically meaningful, it should show
    up most clearly in power markets with stronger gas-price transmission.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    rows = []
    for code, desc in [
        ("DE", "Germany/Luxembourg — continental benchmark"),
        ("FR", "France — nuclear-dominant"),
        ("NL", "Netherlands — TTF hub"),
        ("BE", "Belgium — interconnected gas/power hub"),
        ("IT", "Italy North — gas-heavy power market"),
    ]:
        col = f"price_{code}"
        if col not in master.columns:
            continue

        ret  = np.log(master[col] / master[col].shift(1))
        data = pd.DataFrame({
            "power_ret": ret,
            "composite": signals["composite"],
        }).dropna()

        if len(data) < 100:
            continue

        for lag in [3, 5, 7]:
            try:
                res  = grangercausalitytests(data[["power_ret","composite"]],
                                              maxlag=lag, verbose=False)
                f    = res[lag][0]["ssr_ftest"][0]
                p    = res[lag][0]["ssr_ftest"][1]
                corr = data["composite"].corr(data["power_ret"].shift(-lag))
                rows.append({
                    "country": code, "description": desc, "lag_days": lag,
                    "f_statistic": round(f,4),
                    "p_value": round(p,4),
                    "p_value_raw": round(p,4),
                    "significant_uncorrected": p < ALPHA,
                    "lead_corr": round(corr,4),
                })
            except Exception:
                pass

    df = pd.DataFrame(rows)
    if not df.empty:
        df = _add_fdr_columns(df, group_cols=None)
        piv = df[df["lag_days"]==5].set_index("country")[
            ["f_statistic","p_value","p_value_fdr","significant","lead_corr"]]
        logger.info(f"Cross-country (lag=5):\n{piv.to_string()}")
    return df


def run_nonlinearity_test(master: pd.DataFrame,
                           signals: pd.DataFrame) -> Dict:
    """
    Test whether the storage-price relationship is asymmetric.
    Uses the pre-specified weekly forward-return horizon.

    Hypothesis: below-seasonal storage (high SDI = scarcity) should
    produce larger upward price moves than equivalent surplus produces
    downward moves, due to the asymmetric catastrophic cost of gas shortage.
    """
    ttf_col = _get_ttf_col(master)
    if ttf_col is None:
        return {}

    fwd_col = f"ttf_fwd_{FORWARD_RETURN_HORIZON}d_return"
    data = pd.DataFrame({
        fwd_col: _forward_cumulative_return(master, FORWARD_RETURN_HORIZON),
        "sdi":  signals["sdi"],
    }).dropna()

    # Top 40% SDI = scarcity (storage low, signal positive = bullish)
    # Bottom 40% SDI = surplus (storage high, signal negative = bearish)
    q60 = data["sdi"].quantile(0.60)
    q40 = data["sdi"].quantile(0.40)

    scarcity = data[data["sdi"] >= q60][fwd_col].dropna()
    surplus  = data[data["sdi"] <= q40][fwd_col].dropna()

    t_stat, p_val = stats.ttest_ind(scarcity, surplus, equal_var=False)

    # Regression slopes in each region
    y, x = data[fwd_col].values, data["sdi"].values
    slope, _, r, _, _ = stats.linregress(x, y)
    pos_mask = x >= 0
    neg_mask = x <  0
    sl_pos = stats.linregress(x[pos_mask], y[pos_mask]).slope if pos_mask.sum()>20 else 0
    sl_neg = stats.linregress(x[neg_mask], y[neg_mask]).slope if neg_mask.sum()>20 else 0

    # Asymmetry: scarcity impact / surplus impact
    # sl_pos = slope when SDI>0 (scarcity conditions)
    # sl_neg = slope when SDI<0 (surplus conditions)
    asym = abs(sl_pos) / max(abs(sl_neg), 1e-10)

    # Honest interpretation based on actual results
    sc_avg = scarcity.mean() * 100
    su_avg = surplus.mean()  * 100
    if asym >= 1.5:
        interp = (f"Scarcity has {asym:.1f}× larger {FORWARD_RETURN_HORIZON}-day price impact than surplus. "
                  f"Consistent with asymmetric downside risk of gas shortage.")
    elif asym >= 0.8:
        interp = (f"Scarcity and surplus have broadly symmetric {FORWARD_RETURN_HORIZON}-day price impact "
                  f"(ratio {asym:.2f}×). The physical signal is a symmetric market tightness indicator.")
    else:
        interp = (f"Surplus conditions show larger {FORWARD_RETURN_HORIZON}-day price impact than scarcity "
                  f"(ratio {asym:.2f}×). Real markets show mean-reversion from oversupply.")

    result = {
        "n_scarcity":        len(scarcity),
        "n_surplus":         len(surplus),
        "scarcity_avg_ret":  round(sc_avg, 4),
        "surplus_avg_ret":   round(su_avg, 4),
        "t_statistic":       round(t_stat, 4),
        "p_value":           round(p_val,  4),
        "significant":       p_val < ALPHA,
        "linear_slope":      round(slope,  6),
        "r_squared":         round(r**2,   4),
        "slope_scarcity":    round(sl_pos, 6),
        "slope_surplus":     round(sl_neg, 6),
        "asymmetry_ratio":   round(asym,   2),
        "horizon_days":      FORWARD_RETURN_HORIZON,
        "interpretation":    interp,
    }

    logger.info(f"Non-linearity ({FORWARD_RETURN_HORIZON}d): "
                f"scarcity={sc_avg:+.4f}%  surplus={su_avg:+.4f}%  "
                f"asymmetry={asym:.2f}×  p={p_val:.4f}")
    return result


def compute_spark_spread(master: pd.DataFrame,
                          heat_rate: float = 2.0,
                          emission_factor: float = 0.202) -> pd.Series:
    """
    Clean Spark Spread = Power Price − (heat_rate × Gas Price) − (EF × Carbon Price)
    European convention: heat_rate = 2.0 MWh_gas/MWh_elec (≈50% CCGT efficiency)
    """
    needed = ["price_DE","ttf_price","carbon_price"]
    if not all(c in master.columns for c in needed):
        logger.warning("Spark spread: missing required columns")
        return pd.Series(dtype=float)

    css = (master["price_DE"]
           - heat_rate * master["ttf_price"]
           - emission_factor * master["carbon_price"])
    css.name = "clean_spark_spread"
    return css


def run_spark_spread_analysis(master: pd.DataFrame) -> Dict:
    css = compute_spark_spread(master).dropna()
    if css.empty:
        return {}

    overall = {
        "mean_eur_mwh":  round(css.mean(),  2),
        "std_eur_mwh":   round(css.std(),   2),
        "min_eur_mwh":   round(css.min(),   2),
        "max_eur_mwh":   round(css.max(),   2),
        "pct_negative":  round((css < 0).mean() * 100, 1),
        "n_obs":          int(len(css)),
        "start_date":     str(css.index.min().date()),
        "end_date":       str(css.index.max().date()),
    }

    by_period = {}
    for name, s, e in [
        ("pre_crisis",  "2018-01-01","2021-08-31"),
        ("crisis",      "2021-09-01","2023-03-31"),
        ("post_crisis", "2023-04-01","2024-12-31"),
    ]:
        p = css[s:e]
        if len(p) > 10:
            by_period[name] = {
                "mean":    round(p.mean(), 2),
                "std":     round(p.std(),  2),
                "pct_neg": round((p < 0).mean() * 100, 1),
            }

    logger.info(f"Spark spread: mean={overall['mean_eur_mwh']:.2f}  "
                f"pct_neg={overall['pct_negative']:.1f}%")
    return {"series": css, "overall": overall, "by_period": by_period}


def build_scarcity_risk_dataset(
    master: pd.DataFrame,
    signals: Optional[pd.DataFrame] = None,
    horizon: int = SCARCITY_RISK_HORIZON,
    large_move_quantile: float = LARGE_MOVE_QUANTILE,
) -> pd.DataFrame:
    """
    Build a no-lookahead dataset for market-fragility testing.

    Features use information known at date t:
      - scarcity_z: storage scarcity Z-score, positive = tighter gas balance
      - scarcity_z_change_7d: one-week change in scarcity pressure
      - withdrawal_pressure_7d: unusual one-week storage draw vs. historical
        day-of-year behaviour

    Targets use future date t+1 through t+horizon:
      - next-week realised volatility
      - next-week absolute return
      - large-move flag, defined as the top tail of absolute weekly returns

    The target columns are intentionally forward-looking labels. They are never
    used to construct the features.
    """
    ttf_col = _get_ttf_col(master)
    if ttf_col is None or "storage_pct" not in master.columns:
        return pd.DataFrame()

    from signals.signals import storage_deviation_index, _historical_dayofyear_zscore

    if signals is not None and "sdi" in signals.columns:
        scarcity_z = signals["sdi"].reindex(master.index).astype(float)
    else:
        scarcity_z = storage_deviation_index(master).reindex(master.index)

    storage_pct = master["storage_pct"].astype(float).sort_index()
    raw_withdrawal_7d = storage_pct.shift(7) - storage_pct
    withdrawal_pressure_7d = _historical_dayofyear_zscore(raw_withdrawal_7d)

    fwd_return = _forward_cumulative_return(master, horizon)
    fwd_abs_return_pct = fwd_return.abs() * 100.0
    fwd_vol_pct = _forward_realised_volatility(master, horizon) * 100.0
    large_move_threshold = fwd_abs_return_pct.dropna().quantile(large_move_quantile)
    large_move = fwd_abs_return_pct >= large_move_threshold
    large_move = large_move.where(fwd_abs_return_pct.notna())

    data = pd.DataFrame({
        "scarcity_z": scarcity_z,
        "scarcity_z_change_7d": scarcity_z - scarcity_z.shift(7),
        "withdrawal_pressure_7d": withdrawal_pressure_7d,
        f"fwd_{horizon}d_return_pct": fwd_return * 100.0,
        f"fwd_{horizon}d_abs_return_pct": fwd_abs_return_pct,
        f"fwd_{horizon}d_realised_vol_pct": fwd_vol_pct,
        "large_move": large_move.astype("float"),
    }, index=master.index)
    data.attrs["horizon_days"] = horizon
    data.attrs["large_move_quantile"] = large_move_quantile
    data.attrs["large_move_threshold_pct"] = float(large_move_threshold)
    return data


def run_scarcity_risk_analysis(
    master: pd.DataFrame,
    signals: pd.DataFrame,
    horizon: int = SCARCITY_RISK_HORIZON,
    large_move_quantile: float = LARGE_MOVE_QUANTILE,
) -> Dict:
    """
    Test whether physical scarcity predicts market fragility better than simple
    price direction.

    The analysis compares high-feature days (top quintile) with low-feature days
    (bottom quintile) for two next-week targets:
      1. realised volatility
      2. probability of a large absolute move
    """
    data = build_scarcity_risk_dataset(
        master,
        signals,
        horizon=horizon,
        large_move_quantile=large_move_quantile,
    )
    if data.empty:
        return {}

    feature_names = ["scarcity_z", "scarcity_z_change_7d", "withdrawal_pressure_7d"]
    vol_col = f"fwd_{horizon}d_realised_vol_pct"
    abs_col = f"fwd_{horizon}d_abs_return_pct"
    feature_results = []

    for feature in feature_names:
        valid = data[[feature, vol_col, "large_move"]].dropna()
        if len(valid) < 80 or valid[feature].nunique() < 10:
            continue

        q20 = valid[feature].quantile(0.20)
        q80 = valid[feature].quantile(0.80)
        low = valid[valid[feature] <= q20]
        high = valid[valid[feature] >= q80]
        if len(low) < 20 or len(high) < 20:
            continue

        vol_high = high[vol_col].astype(float)
        vol_low = low[vol_col].astype(float)
        t_stat, p_vol = stats.ttest_ind(vol_high, vol_low, equal_var=False)
        spearman = stats.spearmanr(valid[feature], valid[vol_col], nan_policy="omit")
        high_vol = float(vol_high.mean())
        low_vol = float(vol_low.mean())
        vol_uplift = _pct_uplift(high_vol, low_vol)

        feature_results.append({
            "target": "next_week_realised_volatility",
            "feature": feature,
            "n_high": int(len(high)),
            "n_low": int(len(low)),
            "high_feature_mean": round(float(high[feature].mean()), 4),
            "low_feature_mean": round(float(low[feature].mean()), 4),
            "high_target": round(high_vol, 4),
            "low_target": round(low_vol, 4),
            "uplift_pct": round(vol_uplift, 2),
            "ratio": round(_safe_ratio(high_vol, low_vol), 3),
            "p_value": round(float(p_vol), 4),
            "p_value_raw": round(float(p_vol), 4),
            "significant_uncorrected": bool(p_vol < ALPHA),
            "test": "Welch t-test",
            "rank_corr": round(float(spearman.statistic), 4),
            "rank_corr_p_value": round(float(spearman.pvalue), 4),
        })

        high_large = int(high["large_move"].sum())
        low_large = int(low["large_move"].sum())
        high_non = int(len(high) - high_large)
        low_non = int(len(low) - low_large)
        if min(high_large + high_non, low_large + low_non) > 0:
            _, p_large = stats.fisher_exact(
                [[high_large, high_non], [low_large, low_non]],
                alternative="two-sided",
            )
        else:
            p_large = np.nan
        high_prob = float(high["large_move"].mean() * 100.0)
        low_prob = float(low["large_move"].mean() * 100.0)

        feature_results.append({
            "target": "large_move_probability",
            "feature": feature,
            "n_high": int(len(high)),
            "n_low": int(len(low)),
            "high_feature_mean": round(float(high[feature].mean()), 4),
            "low_feature_mean": round(float(low[feature].mean()), 4),
            "high_target": round(high_prob, 4),
            "low_target": round(low_prob, 4),
            "uplift_pct": round(high_prob - low_prob, 2),
            "ratio": round(_safe_ratio(high_prob, low_prob), 3),
            "p_value": round(float(p_large), 4) if np.isfinite(p_large) else np.nan,
            "p_value_raw": round(float(p_large), 4) if np.isfinite(p_large) else np.nan,
            "significant_uncorrected": bool(np.isfinite(p_large) and p_large < ALPHA),
            "test": "Fisher exact",
            "rank_corr": np.nan,
            "rank_corr_p_value": np.nan,
        })

    feature_df = pd.DataFrame(feature_results)
    if not feature_df.empty:
        feature_df = _add_fdr_columns(feature_df, group_cols=None)
    target_summary = _summarise_scarcity_risk_targets(feature_df, horizon)
    robustness = _scarcity_volatility_robustness(data, horizon)

    metadata = {
        "horizon_days": horizon,
        "large_move_quantile": large_move_quantile,
        "large_move_threshold_pct": round(
            float(data.attrs.get("large_move_threshold_pct", np.nan)), 4
        ),
        "n_observations": int(data[feature_names + [vol_col, "large_move"]].dropna().shape[0]),
        "feature_rule": "top quintile vs bottom quintile",
    }

    if not target_summary.empty:
        logger.info(
            "Scarcity risk analysis:\n%s",
            target_summary[["target", "result", "best_feature", "p_value"]].to_string(index=False),
        )
    return {
        "dataset": data,
        "feature_results": feature_df,
        "target_summary": target_summary,
        "robustness": robustness,
        "metadata": metadata,
    }


def run_stationarity_tests(master: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """
    ADF/KPSS diagnostics for the series used in Granger-style tests.

    Granger causality is designed for stationary series. TTF/power returns are
    usually closer to stationary than price levels, while physical signals are
    seasonal Z-scores. This table makes that assumption explicit.
    """
    rows = []
    ttf_col = _get_ttf_col(master)
    if ttf_col is not None:
        rows.append(_stationarity_row("ttf_log_return", master[ttf_col], "dependent_return"))

    for col in ["composite", "sdi", "lng_surprise", "hdd_anomaly", "renewable_surprise"]:
        if col in signals.columns:
            rows.append(_stationarity_row(col, signals[col], "physical_signal"))

    for code in ["DE", "FR", "NL", "BE", "IT"]:
        price_col = f"price_{code}"
        if price_col in master.columns:
            power_ret = np.log(master[price_col] / master[price_col].shift(1))
            rows.append(_stationarity_row(f"power_return_{code}", power_ret, "cross_market_return"))

    return pd.DataFrame([row for row in rows if row])


def run_signal_diagnostics(signals: pd.DataFrame, weights: Optional[dict] = None) -> Dict:
    """
    Quantify how much the weighted composite is dominated by each component.

    This is intentionally reported because the current research conclusion is
    storage-led: the four inputs are economically motivated, but the configured
    weights make storage the primary driver.
    """
    if weights is None:
        from config import SIGNAL_WEIGHTS
        weights = SIGNAL_WEIGHTS

    mapping = {
        "sdi": "storage_deviation",
        "lng_surprise": "lng_surprise",
        "hdd_anomaly": "heating_anomaly",
        "renewable_surprise": "renewable_surprise",
    }
    needed = list(mapping) + ["composite"]
    data = signals[[c for c in needed if c in signals.columns]].dropna()
    if data.empty or "composite" not in data.columns:
        return {"component_summary": pd.DataFrame(), "metadata": {}}

    total_weight = sum(float(weights.get(key, 0.0)) for key in mapping.values()) or 1.0
    rows = []
    for signal_name, weight_key in mapping.items():
        if signal_name not in data.columns:
            continue
        configured_weight = float(weights.get(weight_key, 0.0)) / total_weight
        signal_std = float(data[signal_name].std())
        weighted_std = configured_weight * signal_std
        rows.append({
            "signal": signal_name,
            "weight_key": weight_key,
            "configured_weight_pct": round(configured_weight * 100, 1),
            "signal_std": round(signal_std, 4),
            "weighted_std_contribution": round(weighted_std, 4),
            "corr_with_composite": round(float(data[signal_name].corr(data["composite"])), 4),
        })

    summary = pd.DataFrame(rows)
    if not summary.empty:
        denom = summary["weighted_std_contribution"].abs().sum()
        summary["abs_weighted_std_share_pct"] = (
            summary["weighted_std_contribution"].abs() / max(denom, 1e-12) * 100
        ).round(1)

    sdi_corr = (
        float(data["sdi"].corr(data["composite"]))
        if "sdi" in data.columns else np.nan
    )
    storage_weight = float(weights.get("storage_deviation", 0.0)) / total_weight
    metadata = {
        "composite_sdi_corr": round(sdi_corr, 4) if np.isfinite(sdi_corr) else np.nan,
        "storage_weight_pct": round(storage_weight * 100, 1),
        "interpretation": (
            "Composite is intentionally storage-led; LNG, weather, and renewables "
            "are secondary context rather than equal drivers."
        ),
    }
    return {"component_summary": summary, "metadata": metadata}


def run_all_analyses(master: pd.DataFrame, signals: pd.DataFrame) -> Dict:
    logger.info("Running full statistical analysis suite...")
    return {
        "granger":       run_granger_tests(master, signals),
        "stationarity":  run_stationarity_tests(master, signals),
        "signal_diagnostics": run_signal_diagnostics(signals),
        "regime":        run_regime_analysis(master, signals),
        "cross_country": run_cross_country_analysis(master, signals),
        "nonlinearity":  run_nonlinearity_test(master, signals),
        "scarcity_risk": run_scarcity_risk_analysis(master, signals),
        "spark_spread":  run_spark_spread_analysis(master),
    }


def _get_ttf_col(master: pd.DataFrame) -> Optional[str]:
    col = next((c for c in master.columns if "ttf_log_return" in c), None)
    if col is None and "ttf_price" in master.columns:
        master["ttf_log_return"] = np.log(
            master["ttf_price"] / master["ttf_price"].shift(1))
        col = "ttf_log_return"
    return col


def _add_fdr_columns(
    df: pd.DataFrame,
    group_cols: Optional[list[str]] = None,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """
    Add Benjamini-Hochberg FDR-adjusted p-values.

    By default the correction is applied across the full table, treating the
    tested signal/lag combinations as one hypothesis family. This is deliberately
    conservative for headline reporting.
    """
    if df.empty or "p_value" not in df.columns:
        return df

    out = df.copy()
    out["p_value_fdr"] = np.nan
    out["significant"] = False

    if group_cols:
        grouped = out.groupby(group_cols, dropna=False).groups.values()
    else:
        grouped = [out.index]

    for idx in grouped:
        pvals = out.loc[idx, "p_value"].astype(float).to_numpy()
        reject, pvals_fdr, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
        out.loc[idx, "p_value_fdr"] = np.round(pvals_fdr, 4)
        out.loc[idx, "significant"] = reject

    return out


def _stationarity_row(name: str, series: pd.Series, role: str) -> Dict:
    """Run ADF and KPSS tests on one cleaned numeric series."""
    from statsmodels.tsa.stattools import adfuller, kpss

    clean = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    clean = clean.loc[clean.notna()]
    if len(clean) < 50 or clean.nunique() < 10:
        return {}

    try:
        adf_stat, adf_p, *_ = adfuller(clean, autolag="AIC")
    except Exception:
        adf_stat, adf_p = np.nan, np.nan

    try:
        from statsmodels.tools.sm_exceptions import InterpolationWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            kpss_stat, kpss_p, *_ = kpss(clean, regression="c", nlags="auto")
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan

    adf_stationary = bool(pd.notna(adf_p) and adf_p < ALPHA)
    kpss_stationary = bool(pd.notna(kpss_p) and kpss_p > ALPHA)
    return {
        "series": name,
        "role": role,
        "n_obs": int(len(clean)),
        "adf_statistic": round(float(adf_stat), 4) if pd.notna(adf_stat) else np.nan,
        "adf_p_value": round(float(adf_p), 4) if pd.notna(adf_p) else np.nan,
        "adf_stationary": adf_stationary,
        "kpss_statistic": round(float(kpss_stat), 4) if pd.notna(kpss_stat) else np.nan,
        "kpss_p_value": round(float(kpss_p), 4) if pd.notna(kpss_p) else np.nan,
        "kpss_stationary": kpss_stationary,
        "stationarity_pass": bool(adf_stationary and kpss_stationary),
    }


def _forward_cumulative_return(
    master: pd.DataFrame,
    horizon: int = FORWARD_RETURN_HORIZON,
) -> pd.Series:
    """Return cumulative future log return from t+1 through t+horizon."""
    ttf_col = _get_ttf_col(master)
    if ttf_col is None:
        return pd.Series(dtype=float)
    returns = master[ttf_col]
    forward = pd.Series(0.0, index=returns.index)
    for step in range(1, horizon + 1):
        forward = forward + returns.shift(-step)
    forward.name = f"fwd_{horizon}d_return"
    return forward


def _forward_realised_volatility(
    master: pd.DataFrame,
    horizon: int = SCARCITY_RISK_HORIZON,
) -> pd.Series:
    """Return realised volatility from returns t+1 through t+horizon."""
    ttf_col = _get_ttf_col(master)
    if ttf_col is None:
        return pd.Series(dtype=float)
    returns = master[ttf_col].astype(float)
    future = pd.concat(
        [returns.shift(-step).rename(f"t_plus_{step}") for step in range(1, horizon + 1)],
        axis=1,
    )
    vol = future.std(axis=1, ddof=0, skipna=False) * np.sqrt(horizon)
    vol.name = f"fwd_{horizon}d_realised_volatility"
    return vol


def _summarise_scarcity_risk_targets(
    feature_df: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Pick the cleanest feature-level result for each scarcity-risk target."""
    if feature_df.empty:
        return pd.DataFrame()

    rows = []
    labels = {
        "next_week_realised_volatility": f"Next-week realised volatility ({horizon}d)",
        "large_move_probability": f"Large-move probability ({horizon}d)",
    }
    target_units = {
        "next_week_realised_volatility": "volatility %",
        "large_move_probability": "probability %",
    }

    for target, label in labels.items():
        sub = feature_df[feature_df["target"] == target].copy()
        if sub.empty:
            continue
        positive = sub[sub["uplift_pct"] > 0].copy()
        ranked = positive if not positive.empty else sub
        ranked["rank_key"] = ranked["p_value"].fillna(1.0)
        best = ranked.sort_values(
            ["rank_key", "uplift_pct"],
            ascending=[True, False],
        ).iloc[0]
        adjusted_p = best.get("p_value_fdr", best["p_value"])
        result = _risk_result_label(adjusted_p, best["uplift_pct"])
        rows.append({
            "target": label,
            "result": result,
            "best_feature": best["feature"],
            "high_target": best["high_target"],
            "low_target": best["low_target"],
            "uplift_pct": best["uplift_pct"],
            "ratio": best["ratio"],
            "p_value": best["p_value"],
            "p_value_fdr": adjusted_p,
            "test": best["test"],
            "unit": target_units[target],
            "interpretation": _risk_interpretation(target, best, result),
        })
    return pd.DataFrame(rows)


def _scarcity_volatility_robustness(
    data: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """
    Check whether the main scarcity-volatility result survives outside the
    2021-2022 crisis period.

    The tested relationship is fixed ex ante: high vs. low ``scarcity_z`` days
    and next-week realised volatility. This avoids quietly changing features
    until a robustness table looks good.
    """
    vol_col = f"fwd_{horizon}d_realised_vol_pct"
    base = data[["scarcity_z", vol_col]].dropna()
    if base.empty:
        return pd.DataFrame()

    periods = [
        ("pre_crisis", "2018-01-01", "2021-08-31"),
        ("crisis", "2021-09-01", "2023-03-31"),
        ("post_crisis", "2023-04-01", "2024-12-31"),
    ]
    rows = []
    for name, start, end in periods:
        rows.append(_scarcity_vol_row(base.loc[start:end], name, horizon))

    crisis_mask = (base.index >= pd.Timestamp("2021-09-01")) & (
        base.index <= pd.Timestamp("2023-03-31")
    )
    rows.append(_scarcity_vol_row(base.loc[~crisis_mask], "excluding_crisis", horizon))

    out = pd.DataFrame([r for r in rows if r])
    if not out.empty:
        out = _add_fdr_columns(out, group_cols=None)
    return out


def _scarcity_vol_row(
    sub: pd.DataFrame,
    label: str,
    horizon: int,
) -> Dict:
    vol_col = f"fwd_{horizon}d_realised_vol_pct"
    sub = sub.dropna()
    if len(sub) < 80 or sub["scarcity_z"].nunique() < 10:
        return {}

    q20 = sub["scarcity_z"].quantile(0.20)
    q80 = sub["scarcity_z"].quantile(0.80)
    low = sub[sub["scarcity_z"] <= q20]
    high = sub[sub["scarcity_z"] >= q80]
    if len(low) < 20 or len(high) < 20:
        return {}

    t_stat, p_val = stats.ttest_ind(high[vol_col], low[vol_col], equal_var=False)
    high_vol = float(high[vol_col].mean())
    low_vol = float(low[vol_col].mean())
    uplift = _pct_uplift(high_vol, low_vol)
    return {
        "period": label,
        "horizon_days": horizon,
        "n_high": int(len(high)),
        "n_low": int(len(low)),
        "high_vol_pct": round(high_vol, 4),
        "low_vol_pct": round(low_vol, 4),
        "uplift_pct": round(uplift, 2),
        "ratio": round(_safe_ratio(high_vol, low_vol), 3),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
        "p_value_raw": round(float(p_val), 4),
        "significant_uncorrected": bool(p_val < ALPHA),
        "interpretation": (
            f"High scarcity_z days have {uplift:+.1f}% higher next-week "
            f"realised volatility in {label.replace('_', ' ')}."
        ),
    }


def _risk_result_label(p_value: float, uplift_pct: float) -> str:
    if pd.notna(p_value) and p_value < 0.05 and uplift_pct > 0:
        return "stronger evidence"
    if pd.notna(p_value) and p_value < 0.10 and uplift_pct > 0:
        return "suggestive evidence"
    if uplift_pct > 0:
        return "positive but weak"
    if pd.notna(p_value) and p_value < 0.05:
        return "inverse relationship"
    return "weak / mixed"


def _risk_interpretation(target: str, row: pd.Series, result: str) -> str:
    feature = str(row["feature"])
    p_value = float(row["p_value"]) if pd.notna(row["p_value"]) else np.nan
    p_value_fdr = float(row.get("p_value_fdr", p_value)) if pd.notna(row.get("p_value_fdr", p_value)) else np.nan
    if target == "next_week_realised_volatility":
        return (
            f"High {feature} days show {row['uplift_pct']:+.1f}% higher next-week "
            f"realised volatility than low {feature} days "
            f"(raw p={p_value:.4f}, FDR p={p_value_fdr:.4f}); {result}."
        )
    return (
        f"High {feature} days show {row['high_target']:.1f}% large-move probability "
        f"vs {row['low_target']:.1f}% in the low group "
        f"(raw p={p_value:.4f}, FDR p={p_value_fdr:.4f}); {result}."
    )


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if abs(den) > 1e-12 else np.nan


def _pct_uplift(high: float, low: float) -> float:
    return (_safe_ratio(high, low) - 1.0) * 100.0 if abs(low) > 1e-12 else np.nan
