"""
Trading Strategy — Fixed-Horizon Backtest
==========================================
The statistical layer identifies a modest physical-financial lead-lag in the
weekly region. Rather than using a threshold-reversal rule that can exit
too early, this module evaluates a pre-specified fixed-horizon holding-period
rule aligned to the project horizon.

Entry rule:  Open position when |composite| > threshold at close of day T
Exit rule:   Close position at close of day T+7 (high-conviction signal window)
Direction:   Long when composite > threshold; Short when composite < -threshold

The backtest is deliberately framed as research validation, not as a live
trading strategy. Its job is to test whether the econometric signal survives
basic transaction costs and walk-forward validation.
"""

import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass
from typing import Dict, Optional

from config import (
    BACKTEST_TRAIN_YEARS,
    MAX_POSITION_RISK,
    SIGNAL_ENTRY_THRESHOLD,
    SIGNAL_HOLDING_PERIOD,
    TRANSACTION_COST_PCT,
)

logger = logging.getLogger(__name__)


@dataclass
class StrategyConfig:
    entry_threshold:   float = SIGNAL_ENTRY_THRESHOLD
    holding_period:    int   = SIGNAL_HOLDING_PERIOD
    max_position_risk: float = MAX_POSITION_RISK
    transaction_cost:  float = TRANSACTION_COST_PCT
    train_years:       int   = BACKTEST_TRAIN_YEARS
    max_concurrent:    int   = 3      # Max overlapping positions (diversification)


def run_backtest(master: pd.DataFrame,
                  signals: pd.DataFrame,
                  config: Optional[StrategyConfig] = None) -> pd.DataFrame:
    """
    Fixed-horizon walk-forward backtest.

    At each day T where |composite| > threshold:
      - Open a position in the direction of the composite signal
      - Close exactly 'holding_period' days later
      - Multiple overlapping positions are allowed (capped at max_concurrent)
      - Position is sized proportionally to |composite| strength

    Walk-forward schedule (5 test years):
      Train 2018-2019 → Test 2020
      Train 2018-2020 → Test 2021
      Train 2018-2021 → Test 2022  (energy crisis)
      Train 2018-2022 → Test 2023
      Train 2018-2023 → Test 2024
    """
    if config is None:
        config = StrategyConfig()

    # Prepare TTF log returns
    if "ttf_log_return" not in master.columns:
        if "ttf_price" in master.columns:
            master = master.copy()
            master["ttf_log_return"] = np.log(
                master["ttf_price"] / master["ttf_price"].shift(1)
            )
        else:
            logger.error("No TTF return data for backtest")
            return pd.DataFrame()

    combined = pd.DataFrame({
        "ttf_return": master["ttf_log_return"],
        "composite":  signals["composite"],
        "regime":     signals["regime"],
    }).dropna(subset=["ttf_return", "composite"])
    if "ttf_observed" in master.columns:
        combined["ttf_observed"] = master["ttf_observed"].reindex(combined.index).astype(bool)

    if len(combined) < 300:
        logger.error("Insufficient data for backtest")
        return pd.DataFrame()

    min_year = combined.index.year.min()
    max_year = combined.index.year.max()
    segments = []

    for test_year in range(min_year + config.train_years, max_year + 1):
        train = combined[combined.index.year <  test_year]
        test  = combined[combined.index.year == test_year]
        if len(test) < 20 or len(train) < 50:
            continue

        # Estimate vol from training period for position sizing
        train_vol = max(train["ttf_return"].std(), 0.001)

        result = _fixed_horizon_backtest(test, train_vol, config)
        result["test_year"] = test_year
        result["train_ttf_effective_coverage_pct"] = round(train["ttf_return"].notna().mean() * 100, 1)
        result["test_ttf_effective_coverage_pct"] = round(test["ttf_return"].notna().mean() * 100, 1)
        if "ttf_observed" in combined.columns:
            result["train_ttf_observed_coverage_pct"] = round(train["ttf_observed"].mean() * 100, 1)
            result["test_ttf_observed_coverage_pct"] = round(test["ttf_observed"].mean() * 100, 1)
        else:
            result["train_ttf_observed_coverage_pct"] = np.nan
            result["test_ttf_observed_coverage_pct"] = np.nan
        segments.append(result)

    if not segments:
        logger.error("No backtest segments produced")
        return pd.DataFrame()

    bt = pd.concat(segments).sort_index()
    bt["cum_net_pnl"] = bt["net_pnl"].cumsum()
    bt["running_max"] = bt["cum_net_pnl"].cummax()
    bt["drawdown"]    = bt["cum_net_pnl"] - bt["running_max"]

    logger.info(f"Backtest: {len(bt):,} days | "
                f"{bt['test_year'].nunique()} test years "
                f"({bt['test_year'].min()}–{bt['test_year'].max()})")
    return bt


def _fixed_horizon_backtest(data: pd.DataFrame,
                              train_vol: float,
                              config: StrategyConfig) -> pd.DataFrame:
    """
    Fixed-horizon strategy on a single test period.

    Tracks overlapping open positions. Each position contributes to the
    daily P&L during its holding period, then closes automatically.
    """
    n       = len(data)
    dates   = data.index
    ret     = data["ttf_return"].values
    comp    = data["composite"].values
    regimes = data["regime"].values

    # Track open positions: list of (entry_day, direction, size)
    open_positions = []

    daily_gross_pnl = np.zeros(n)
    daily_tcost     = np.zeros(n)
    daily_n_open    = np.zeros(n, dtype=int)

    for i in range(n):
        sig = comp[i]

        # Close any positions that have reached their holding period
        still_open = []
        for entry_day, direction, size in open_positions:
            age = i - entry_day
            if age <= config.holding_period:
                daily_gross_pnl[i] += direction * size * ret[i]
            if age >= config.holding_period:
                daily_tcost[i] += size * config.transaction_cost
            else:
                still_open.append((entry_day, direction, size))
        open_positions = still_open

        # Open new position if signal strong enough and capacity available
        if (abs(sig) > config.entry_threshold and
                len(open_positions) < config.max_concurrent and
                i + config.holding_period < n):

            direction = 1.0 if sig > 0 else -1.0

            # Kelly-inspired sizing: signal strength / vol, capped at max_risk
            raw_size  = abs(sig) / (train_vol * 25.0)
            size      = min(raw_size, config.max_position_risk)
            size      = size / config.max_concurrent  # Divide by max slots

            open_positions.append((i, direction, size))
            daily_tcost[i] += size * config.transaction_cost  # Entry cost
        daily_n_open[i] = len(open_positions)

    daily_net_pnl = daily_gross_pnl - daily_tcost

    return pd.DataFrame({
        "composite":  data["composite"],
        "ttf_return": data["ttf_return"],
        "gross_pnl":  daily_gross_pnl,
        "net_pnl":    daily_net_pnl,
        "tcost":      daily_tcost,
        "regime":     data["regime"],
        "n_open":     daily_n_open,
        "holding_period": config.holding_period,
    }, index=dates)


def compute_performance(bt: pd.DataFrame, ann: int = 252) -> Dict:
    """Comprehensive performance metrics: overall, by year, by regime."""
    if bt.empty:
        return {}

    ret = bt["net_pnl"].fillna(0.0)

    # ── Overall ──────────────────────────────────────────────
    ann_ret = ret.mean()  * ann
    ann_vol = ret.std()   * np.sqrt(ann)
    sharpe  = ann_ret / max(ann_vol, 1e-10)

    down_vol = ret[ret < 0].std() * np.sqrt(ann)
    sortino  = ann_ret / max(down_vol, 1e-10)

    max_dd   = bt["drawdown"].min()
    calmar   = ann_ret / max(abs(max_dd), 1e-10)

    trades    = ret[ret != 0]
    win_rate  = (trades > 0).mean() if len(trades) > 0 else 0.0
    gross_win = trades[trades > 0].sum()
    gross_loss= abs(trades[trades < 0].sum())
    pf        = gross_win / max(gross_loss, 1e-10)

    overall = {
        "total_days":         len(bt),
        "trading_days":       int(len(trades)),
        "ann_return_pct":     round(ann_ret  * 100, 2),
        "ann_volatility_pct": round(ann_vol  * 100, 2),
        "sharpe_ratio":       round(sharpe,  3),
        "sortino_ratio":      round(sortino, 3),
        "calmar_ratio":       round(calmar,  3),
        "max_drawdown_pct":   round(max_dd   * 100, 2),
        "win_rate_pct":       round(win_rate * 100, 1),
        "profit_factor":      round(pf,       3),
        "total_return_pct":   round(ret.sum() * 100, 2),
    }

    # ── By year ───────────────────────────────────────────────
    annual_rows = []
    for year, grp in bt.groupby("test_year"):
        r  = grp["net_pnl"].fillna(0.0)
        yr = r.mean()  * ann
        yv = r.std()   * np.sqrt(ann)
        annual_rows.append({
            "year":           int(year),
            "ann_return_pct": round(yr * 100, 2),
            "sharpe":         round(yr / max(yv, 1e-10), 3),
            "max_dd_pct":     round(grp["drawdown"].min() * 100, 2),
            "trading_days":   int((r != 0).sum()),
            "train_ttf_observed_coverage_pct": _first_valid_pct(
                grp.get("train_ttf_observed_coverage_pct")
            ),
            "test_ttf_observed_coverage_pct": _first_valid_pct(
                grp.get("test_ttf_observed_coverage_pct")
            ),
        })
    by_year = pd.DataFrame(annual_rows)

    # ── By regime ─────────────────────────────────────────────
    regime_rows = []
    for regime, grp in bt.groupby("regime"):
        r  = grp["net_pnl"].fillna(0.0)
        rr = r.mean()  * ann
        rv = r.std()   * np.sqrt(ann)
        tr = r[r != 0]
        regime_rows.append({
            "regime":         regime,
            "n_days":         len(r),
            "ann_return_pct": round(rr * 100, 2),
            "sharpe":         round(rr / max(rv, 1e-10), 3),
            "win_rate_pct":   round((tr > 0).mean() * 100, 1) if len(tr) > 0 else 0.0,
        })
    by_regime = pd.DataFrame(regime_rows)

    logger.info("=" * 52)
    holding_period = int(bt.get("holding_period", pd.Series([0])).iloc[0])
    label = f"{holding_period}-day fixed-horizon" if holding_period else "fixed-horizon"
    logger.info(f"BACKTEST PERFORMANCE  ({label})")
    logger.info(f"  Ann. Return:   {overall['ann_return_pct']:+.2f}%")
    logger.info(f"  Sharpe:         {overall['sharpe_ratio']:.3f}")
    logger.info(f"  Sortino:        {overall['sortino_ratio']:.3f}")
    logger.info(f"  Max Drawdown:  {overall['max_drawdown_pct']:.2f}%")
    logger.info(f"  Win Rate:       {overall['win_rate_pct']:.1f}%")
    logger.info("=" * 52)

    return {"overall": overall, "by_year": by_year, "by_regime": by_regime}


def _first_valid_pct(series) -> float:
    """Return a stable coverage diagnostic for annual performance tables."""
    if series is None:
        return np.nan
    values = pd.Series(series).dropna()
    return round(float(values.iloc[0]), 1) if len(values) else np.nan
