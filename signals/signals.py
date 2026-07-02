"""
Signal Construction
===================
Builds four physically-motivated trading signals from raw data,
then combines them into a composite score.

Signal 1: Storage Deviation Index  — How far is storage from seasonal norm?
Signal 2: LNG Surprise             — More/less LNG than rolling baseline?
Signal 3: Heating Demand Anomaly   — Colder/warmer than seasonal expected?
Signal 4: Renewable Generation Surprise — Wind/solar above/below forecast?

Sign convention (consistent across all signals and composite):
  Positive → bullish TTF (physical scarcity / upward price pressure)
  Negative → bearish TTF (physical surplus  / downward price pressure)
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _historical_dayofyear_zscore(series: pd.Series) -> pd.Series:
    """
    Estimate a day-of-year Z-score using only information available before
    each observation.

    A full-sample seasonal average is convenient, but it leaks future years
    into past signals. This helper keeps the backtest honest by using prior
    observations for the same calendar day, with a shifted 365-day rolling
    fallback while the same-day history is still sparse.
    """
    series = series.astype(float).sort_index()
    historical_mean = pd.Series(np.nan, index=series.index, dtype=float)
    historical_std = pd.Series(np.nan, index=series.index, dtype=float)
    history_by_doy: dict[int, list[float]] = {}

    for date, value in series.items():
        doy = int(date.dayofyear)
        history = history_by_doy.setdefault(doy, [])
        if len(history) >= 2:
            historical_mean.loc[date] = float(np.mean(history))
            historical_std.loc[date] = max(float(np.std(history, ddof=1)), 0.01)
        if np.isfinite(value):
            history.append(float(value))

    shifted = series.shift(1)
    fallback_mean = shifted.rolling(365, min_periods=30).mean()
    fallback_std = shifted.rolling(365, min_periods=30).std().clip(lower=0.01)

    mean = historical_mean.combine_first(fallback_mean)
    std = historical_std.combine_first(fallback_std)
    return (series - mean) / std


# ══════════════════════════════════════════════════════════════
# INDIVIDUAL SIGNALS
# ══════════════════════════════════════════════════════════════

def storage_deviation_index(df: pd.DataFrame) -> pd.Series:
    """
    Signal 1: Storage Deviation Index (SDI)
    ========================================
    Z-score of European gas storage vs. its day-of-year seasonal average.

    Positive output = storage BELOW seasonal norm = physical scarcity = bullish TTF
    Negative output = storage ABOVE seasonal norm = physical surplus  = bearish TTF

    Implementation:
      - Always recompute the storage Z-score from raw ``storage_pct``.
      - Never trust a precomputed ``deviation`` column for backtesting, because
        source-level deviations are often full-sample seasonal calculations and
        can leak future information into historical signals.
      - Negate raw Z-score so sign convention matches other signals.
    """
    if "storage_pct" not in df.columns:
        logger.error("storage_pct not found; SDI unavailable")
        return pd.Series(dtype=float, name="sdi")

    raw_z = _historical_dayofyear_zscore(df["storage_pct"])
    sdi = -raw_z

    sdi.name = "sdi"
    return sdi


def _raw_storage_zscore(df: pd.DataFrame) -> pd.Series:
    """
    Un-negated storage Z-score used ONLY for regime classification.
    Positive = above average = surplus. Negative = below average = scarcity.

    As with the trading signal, this deliberately ignores any precomputed
    ``deviation`` column to avoid source-level look-ahead leakage.
    """
    if "storage_pct" not in df.columns:
        return pd.Series(0.0, index=df.index)
    return _historical_dayofyear_zscore(df["storage_pct"])


def lng_surprise_index(df: pd.DataFrame, window: int = 30) -> pd.Series:
    """
    Signal 2: LNG Surprise Index
    =============================
    Z-score of daily LNG send-out vs. its 30-day rolling mean.
    Captures unexpected supply changes from LNG cargo diversions.

    Positive = less LNG than expected = tighter supply = bullish TTF
    Negative = more LNG than expected = looser supply  = bearish TTF
    """
    col = next(
        (c for c in ["lng_sendout", "sendout", "lng_lng_sendout"] if c in df.columns),
        None
    )
    if col is None:
        logger.warning("No LNG sendout column; signal set to zero")
        return pd.Series(0.0, index=df.index, name="lng_surprise")

    sendout     = df[col].copy()
    rolling_avg = sendout.rolling(window, min_periods=5).mean()
    rolling_std = sendout.rolling(window, min_periods=5).std().clip(lower=1.0)

    surprise     = -(sendout - rolling_avg) / rolling_std  # Negate: less LNG → positive
    surprise.name = "lng_surprise"
    return surprise


def heating_demand_anomaly(df: pd.DataFrame) -> pd.Series:
    """
    Signal 3: Heating Demand Anomaly
    ==================================
    Weighted-average HDD deviation from seasonal norm
    (Germany 40%, France 30%, Netherlands 30%).

    Positive = colder than seasonal expected → higher gas demand → bullish TTF
    Negative = warmer than seasonal expected → lower gas demand  → bearish TTF
    """
    # Always compute from raw HDD rather than trusting precomputed anomalies.
    # Weather pipelines often build seasonal averages from the full sample,
    # which would leak future temperatures into historical backtests.
    for col in ["wx_hdd", "hdd"]:
        if col in df.columns:
            hdd      = df[col].copy()
            anomaly = _historical_dayofyear_zscore(hdd)
            anomaly.name = "hdd_anomaly"
            return anomaly

    logger.warning("No HDD data; heating signal set to zero")
    return pd.Series(0.0, index=df.index, name="hdd_anomaly")


def renewable_surprise_index(df: pd.DataFrame) -> pd.Series:
    """
    Signal 4: Renewable Generation Surprise
    =========================================
    Actual wind + solar generation vs. ENTSO-E day-ahead forecast,
    normalised by rolling installed capacity proxy.

    When renewables underperform their forecast, gas-fired generation
    must fill the gap, driving day-ahead gas demand.

    Positive = renewables BELOW forecast → more gas needed → bullish TTF
    Negative = renewables ABOVE forecast → less gas needed → bearish TTF
    """
    wind_act  = next((c for c in df.columns if "wind_actual"    in c), None)
    wind_fct  = next((c for c in df.columns if "wind_forecast"  in c), None)
    sol_act   = next((c for c in df.columns if "solar_actual"   in c), None)
    sol_fct   = next((c for c in df.columns if "solar_forecast" in c), None)

    if wind_act and wind_fct:
        actual   = df[wind_act].fillna(0) + (df[sol_act].fillna(0)  if sol_act  else 0)
        forecast = df[wind_fct].fillna(0) + (df[sol_fct].fillna(0)  if sol_fct  else 0)
        capacity = forecast.rolling(90, min_periods=14).quantile(0.95).clip(lower=0.01)
        surprise = -(actual - forecast) / capacity  # Negate: shortfall → positive
        surprise = surprise.clip(-3, 3)
        surprise.name = "renewable_surprise"
        return surprise

    # Fallback: use pre-computed renew_surprise column
    for col in ["ren_renew_surprise", "renew_surprise"]:
        if col in df.columns:
            s      = -df[col].copy()   # Negate for consistent sign convention
            s.name = "renewable_surprise"
            return s

    logger.warning("No renewable data; signal set to zero")
    return pd.Series(0.0, index=df.index, name="renewable_surprise")


# ══════════════════════════════════════════════════════════════
# COMPOSITE SIGNAL
# ══════════════════════════════════════════════════════════════

def build_composite_signal(df: pd.DataFrame,
                            weights: Optional[dict] = None) -> pd.DataFrame:
    """
    Build four signals and combine into a single composite score.

    Method:
      1. Build each signal (all already positive = bullish by convention)
      2. Z-normalise each using its own rolling 252-day mean/std
      3. Combine with weights into composite (one normalisation only)
      4. Classify regime from raw storage Z-score (not from composite)

    Returns DataFrame: sdi | lng_surprise | hdd_anomaly |
                       renewable_surprise | composite | regime
    """
    if weights is None:
        from config import SIGNAL_WEIGHTS
        weights = SIGNAL_WEIGHTS

    # ── Build raw signals ──────────────────────────────────────
    s1 = storage_deviation_index(df)
    s2 = lng_surprise_index(df)
    s3 = heating_demand_anomaly(df)
    s4 = renewable_surprise_index(df)

    raw = pd.concat([s1, s2, s3, s4], axis=1)

    # ── Z-normalise each signal independently ────────────────
    normed = pd.DataFrame(index=raw.index)
    for col in raw.columns:
        mu  = raw[col].rolling(252, min_periods=30).mean()
        sig = raw[col].rolling(252, min_periods=30).std().clip(lower=0.01)
        normed[col] = (raw[col] - mu) / sig

    # ── Weighted composite (single normalisation) ─────────────
    w = np.array([
        weights.get("storage_deviation",  0.85),
        weights.get("lng_surprise",        0.05),
        weights.get("heating_anomaly",     0.05),
        weights.get("renewable_surprise",  0.05),
    ])
    w /= w.sum()

    composite = pd.Series(
        (normed.values * w).sum(axis=1),
        index=raw.index,
        name="composite"
    )

    # ── Regime from raw storage Z-score (correct direction) ───
    storage_z = _raw_storage_zscore(df)

    from config import STORAGE_SCARCITY_THRESHOLD
    thr    = abs(STORAGE_SCARCITY_THRESHOLD)
    regime = pd.Series("normal", index=df.index, name="regime")
    regime[storage_z >  thr] = "oversupply"   # High storage = surplus
    regime[storage_z < -thr] = "scarcity"     # Low storage  = scarcity

    # ── Assemble ───────────────────────────────────────────────
    out = pd.DataFrame({
        "sdi":                normed["sdi"],
        "lng_surprise":       normed["lng_surprise"],
        "hdd_anomaly":        normed["hdd_anomaly"],
        "renewable_surprise": normed["renewable_surprise"],
        "composite":          composite,
        "regime":             regime,
    }, index=df.index).dropna(subset=["composite"])

    logger.info(
        f"Signals: {len(out):,} obs | "
        f"composite mean={out['composite'].mean():.3f}  "
        f"std={out['composite'].std():.3f}"
    )
    counts = out["regime"].value_counts()
    for r, n in counts.items():
        logger.info(f"  {r:12s}: {n:4d} days ({n/len(out):.0%})")

    return out
