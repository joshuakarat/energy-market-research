"""
Synthetic Data Generator
========================
Generates statistically realistic European energy market data for
demonstration when API keys are not configured.

Key design feature: historical-only storage deviations predict TTF prices
with a LAGGED relationship (3-7 days), matching the physical-financial
lead-lag that the project is designed to detect. This keeps demo mode aligned
with the no-lookahead methodology used in the real signal pipeline.

Data mimics real European gas/power market dynamics:
  - Seasonal storage patterns (injection April–Oct, withdrawal Oct–Mar)
  - The 2021–2022 energy crisis (storage deficit, price spike)
  - Post-crisis normalisation (2023–2024)
  - Realistic Ornstein-Uhlenbeck price dynamics
  - Gas–power–carbon interconnections
  - Explicit 5-day physical-financial lead-lag
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")


def generate_all_data(start: str = "2018-01-01",
                      end: str   = "2024-12-31",
                      seed: int  = 42) -> dict:
    """
    Generate all synthetic datasets with realistic market dynamics.
    Returns dict with keys: storage, lng, weather, ttf, power, carbon
    """
    np.random.seed(seed)
    dates = pd.date_range(start, end, freq="D")

    storage = _generate_storage(dates)
    lng     = _generate_lng(dates)
    weather = _generate_weather(dates)
    ttf     = _generate_ttf(dates, storage, lng, weather)
    power   = _generate_power(dates, ttf)
    carbon  = _generate_carbon(dates)

    return {
        "storage": storage,
        "ttf":     ttf,
        "power":   power,
        "carbon":  carbon,
        "lng":     lng,
        "weather": weather,
    }


# ── Helpers ────────────────────────────────────────────────────────────────

def _year_fraction(dates: pd.DatetimeIndex) -> np.ndarray:
    return (dates.dayofyear - 1) / 365.0


def _crisis_mask(dates: pd.DatetimeIndex) -> dict:
    """Vectorised crisis period masks — no Python loops."""
    ts = pd.Series(dates)
    return {
        "buildup":    ((ts >= "2021-09-01") & (ts <= "2021-12-31")).values,
        "peak":       ((ts >= "2022-01-01") & (ts <= "2022-10-31")).values,
        "easing":     ((ts >= "2022-11-01") & (ts <= "2023-03-31")).values,
        "post":       (ts >= "2023-04-01").values,
        "lng_ramp":   (ts >= "2022-06-01").values,
    }


def _historical_dayofyear_zscore(series: pd.Series) -> pd.Series:
    """
    No-lookahead day-of-year Z-score used by the synthetic price generator.

    This mirrors the production signal logic so demo data does not depend on a
    full-sample seasonal deviation that would be unavailable in real time.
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
    return ((series - mean) / std).fillna(0.0)


# ── Storage ────────────────────────────────────────────────────────────────

def _generate_storage(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    European gas storage (% of working gas volume).
    Seasonal: peaks ~1 Nov, troughs ~1 April.
    2022: severely depleted by Russian gas cutoff.
    """
    n  = len(dates)
    yf = _year_fraction(dates)
    cm = _crisis_mask(dates)

    # Seasonal baseline
    seasonal = 0.60 + 0.28 * np.cos(2 * np.pi * (yf - 0.83))

    # Crisis adjustment (vectorised)
    t_buildup = np.clip(
        (dates - pd.Timestamp("2021-09-01")).days / 120, 0, 1
    )
    t_easing = np.clip(
        (dates - pd.Timestamp("2022-11-01")).days / 150, 0, 1
    )
    # Early 2019: European storage was above seasonal (mild winter 2018-19)
    early_surplus = ((dates >= "2019-03-01") & (dates <= "2019-10-31")).astype(float)
    # Post-crisis: EU storage mandate pushed storage above 80% target (above seasonal)
    post_surplus  = ((dates >= "2023-04-01") & (dates <= "2024-12-31")).astype(float)
    t_post = np.clip((dates - pd.Timestamp("2023-04-01")).days / 200, 0, 1)

    crisis_adj = (
          cm["buildup"]   * (-0.08 * t_buildup)
        + cm["peak"]      * -0.25
        + cm["easing"]    * (-0.18 + 0.16 * t_easing)
        + early_surplus   *  0.12   # 2019 above-average storage
        + post_surplus    * (0.10 + 0.06 * t_post)  # EU mandate surplus
    )

    # Random walk component (mean-reverting)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.97 * noise[i-1] + np.random.normal(0, 0.003)
    noise -= noise.mean()

    storage_pct = np.clip(seasonal + crisis_adj + noise, 0.05, 1.0)
    seasonal_avg = seasonal.copy()
    deviation    = (storage_pct - seasonal_avg) / 0.12  # σ from seasonal norm

    df = pd.DataFrame({
        "storage_pct":    storage_pct,
        "seasonal_avg":   seasonal_avg,
        "deviation":      deviation,
        "working_volume": 1_100_000.0,
        "full_volume":    storage_pct * 1_100_000.0,
    }, index=dates)
    return df


# ── LNG ────────────────────────────────────────────────────────────────────

def _generate_lng(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """European LNG terminal send-out (GWh/day), with post-Russia ramp-up."""
    n  = len(dates)
    yf = _year_fraction(dates)
    cm = _crisis_mask(dates)

    seasonal = 1200 + 400 * np.cos(2 * np.pi * yf)

    # Post-Russia LNG ramp: ramped from Jun-2022 over 12 months
    ramp_days  = np.clip((dates - pd.Timestamp("2022-06-01")).days, 0, 365)
    lng_ramp   = cm["lng_ramp"] * 500 * (ramp_days / 365)

    # Mean-reverting noise
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.95 * noise[i-1] + np.random.normal(0, 20)
    noise -= noise.mean()

    sendout     = np.maximum(seasonal + lng_ramp + noise, 100)
    rolling_avg = pd.Series(sendout, index=dates).rolling(30, min_periods=5).mean().bfill().values
    surprise    = (sendout - rolling_avg) / (rolling_avg.clip(min=1) + 1e-9)

    return pd.DataFrame({
        "sendout":     sendout,
        "rolling_avg": rolling_avg,
        "surprise":    surprise,
    }, index=dates)


# ── Weather ────────────────────────────────────────────────────────────────

def _generate_weather(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Consumption-weighted temperature and Heating Degree Days."""
    yf   = _year_fraction(dates)
    temp = 10.0 + 12.0 * np.cos(2 * np.pi * (yf - 0.55)) + np.random.normal(0, 1.5, len(dates))
    seasonal_temp = 10.0 + 12.0 * np.cos(2 * np.pi * (yf - 0.55))

    hdd          = np.maximum(0.0, 15.5 - temp)
    hdd_seasonal = np.maximum(0.0, 15.5 - seasonal_temp)

    hdd_s     = pd.Series(hdd,          index=dates)
    hdd_seas  = pd.Series(hdd_seasonal, index=dates)
    anomaly   = (hdd_s - hdd_seas) / (hdd_seas.std() + 1e-9)

    return pd.DataFrame({
        "temperature":   temp,
        "temp_seasonal": seasonal_temp,
        "hdd":           hdd,
        "hdd_seasonal":  hdd_seasonal,
        "hdd_anomaly":   anomaly.values,
    }, index=dates)


# ── TTF Natural Gas Price ──────────────────────────────────────────────────

def _generate_ttf(dates: pd.DatetimeIndex,
                  storage: pd.DataFrame,
                  lng: pd.DataFrame,
                  weather: pd.DataFrame) -> pd.DataFrame:
    """
    TTF natural gas prices (€/MWh).

    Core design: physical signals predict prices with a LAGGED relationship.
    This ensures Granger causality tests correctly identify the
    physical-financial lead-lag — the project's central finding.

    Lags used:
      Storage deviation: 5-day lag  (historical-only storage Z-score)
      LNG surprise:      2-day lag  (cargo diversions visible 1-3 days before impact)
      HDD anomaly:       1-day lag  (demand adjustments nearly immediate)
    """
    n  = len(dates)
    yf = _year_fraction(dates)
    cm = _crisis_mask(dates)

    # Seasonal base price
    seasonal = 20.0 + 8.0 * np.cos(2 * np.pi * (yf - 0.95))

    # ── Physical signals with explicit lags ──────────────────────────
    # Storage: 5-day lag. Low storage → higher price 5 days later.
    storage_dev = _historical_dayofyear_zscore(storage["storage_pct"]).clip(-4, 4).values
    storage_lagged = np.zeros(n)
    storage_lagged[5:] = storage_dev[:-5]   # 5-day lag
    storage_lagged[:5] = storage_dev[:5]     # Fill early period
    storage_effect = -16.0 * storage_lagged  # Negative deviation → positive price impact

    # LNG: 2-day lag. Less LNG than expected → higher price 2 days later.
    lng_surprise = lng["surprise"].values
    lng_lagged = np.zeros(n)
    lng_lagged[2:] = lng_surprise[:-2]
    lng_lagged[:2] = lng_surprise[:2]
    lng_effect = -8.0 * lng_lagged  # Less LNG → positive price impact

    # HDD anomaly: 1-day lag. Cold snap → higher price next day.
    hdd_anom = weather["hdd_anomaly"].values
    hdd_lagged = np.zeros(n)
    hdd_lagged[1:] = hdd_anom[:-1]
    hdd_lagged[:1] = hdd_anom[:1]
    hdd_effect = 3.0 * hdd_lagged

    # ── Crisis premium (vectorised) ──────────────────────────────────
    t_buildup    = np.clip((dates - pd.Timestamp("2021-09-01")).days / 180, 0, 1)
    crisis_prem  = (
          cm["buildup"] * (80 * t_buildup)
        + cm["peak"]    * 140.0
        + cm["easing"]  * 60.0
    )

    # ── Ornstein-Uhlenbeck noise ─────────────────────────────────────
    noise = np.zeros(n)
    theta, sigma = 0.04, 2.0
    for i in range(1, n):
        noise[i] = noise[i-1] * (1 - theta) + np.random.normal(0, sigma)

    price = np.maximum(
        seasonal + storage_effect + lng_effect + hdd_effect + crisis_prem + noise,
        2.0
    )
    log_ret = np.concatenate([[0.0], np.diff(np.log(np.maximum(price, 1e-6)))])

    return pd.DataFrame({
        "price":      price,
        "log_return": log_ret,
    }, index=dates)


# ── Power Prices ───────────────────────────────────────────────────────────

def _generate_power(dates: pd.DatetimeIndex,
                    ttf: pd.DataFrame) -> pd.DataFrame:
    """
    European day-ahead power prices (€/MWh) for DE, FR, NL.
    DE/NL are gas-price sensitive; FR is nuclear-dominant.
    """
    n  = len(dates)
    yf = _year_fraction(dates)

    demand         = 1.0 + 0.35 * np.cos(2 * np.pi * yf)
    renew_surprise = np.random.normal(0, 0.1, n)

    prices = {}
    for country, gas_beta, renew_imp, base in [
        ("DE", 1.10, -8.0, 45.0),
        ("FR", 0.55, -5.0, 40.0),  # Nuclear dominant
        ("NL", 1.05, -7.0, 43.0),
    ]:
        noise = np.zeros(n)
        for i in range(1, n):
            noise[i] = 0.92 * noise[i-1] + np.random.normal(0, 1.2)
        noise -= noise.mean()
        p = (base
             + gas_beta * (ttf["price"].values - 20.0)
             + renew_imp * renew_surprise
             + 15.0 * demand
             + noise)
        prices[country] = np.maximum(p, 0.0)

    # Wind and solar generation (used in renewable surprise signal)
    wind_capacity  = np.clip(0.35 + 0.05 * np.random.randn(n), 0, 1)
    solar_capacity = np.maximum(
        0.0,
        0.15 + 0.12 * np.cos(2 * np.pi * (yf - 0.45)) + 0.03 * np.random.randn(n)
    )
    wind_forecast  = np.clip(wind_capacity  + 0.03 * np.random.randn(n), 0, 1)
    solar_forecast = np.maximum(solar_capacity + 0.02 * np.random.randn(n), 0)

    return pd.DataFrame({
        "price_DE":       prices["DE"],
        "price_FR":       prices["FR"],
        "price_NL":       prices["NL"],
        "wind_actual":    wind_capacity,
        "solar_actual":   solar_capacity,
        "wind_forecast":  wind_forecast,
        "solar_forecast": solar_forecast,
        "renew_surprise": renew_surprise,
    }, index=dates)


# ── Carbon ─────────────────────────────────────────────────────────────────

def _generate_carbon(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """EU ETS carbon allowance prices (€/tonne CO2)."""
    n  = len(dates)
    cm = _crisis_mask(dates)

    # Secular trend: ~8 EUR in 2018, ~65 EUR by 2024
    trend = np.linspace(8.0, 65.0, n)

    # Crisis spike then partial pullback
    t_spike = np.clip((dates - pd.Timestamp("2022-01-01")).days / 180, 0, 1)
    t_pull  = np.clip((dates - pd.Timestamp("2022-07-01")).days / 550, 0, 1)
    crisis_adj = cm["peak"] * 20.0 * t_spike - (dates >= "2022-07-01").astype(float) * 15.0 * t_pull

    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.98 * noise[i-1] + np.random.normal(0, 0.6)
    noise -= noise.mean()

    price = np.maximum(trend + crisis_adj + noise, 5.0)
    return pd.DataFrame({"price": price}, index=dates)
