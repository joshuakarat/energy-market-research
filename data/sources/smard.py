"""
SMARD Data Source — German Electricity Market Data
===================================================
Bundesnetzagentur's official electricity market data platform.
Completely free, no API key required, CC BY 4.0 licence.

Provides:
  - German day-ahead power prices (€/MWh)  — back to 2015
  - Wind onshore generation (GWh)           — back to 2015
  - Wind offshore generation (GWh)          — back to 2015
  - Solar PV generation (GWh)              — back to 2015

API documentation: https://github.com/bundesAPI/smard-api
Data portal:       https://www.smard.de

This substitutes for ENTSO-E (Germany only) while the ENTSO-E
token is pending. Once ENTSO-E arrives, SMARD data is still
useful as a validation cross-check.
"""

import requests
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

BASE_URL = "https://www.smard.de/app/chart_data"

# SMARD filter codes
FILTERS = {
    "day_ahead_price": 4169,   # Day-ahead market price DE/LU (€/MWh)
    "wind_onshore":    1223,   # Wind onshore generation (MWh)
    "wind_offshore":   1225,   # Wind offshore generation (MWh)
    "solar":           4067,   # Solar PV generation (MWh)
    "load":            5000,   # Total grid load (MWh)
    "gas_generation":  4066,   # Natural gas generation (MWh)
}


def _ts_to_dt(ts_ms: int) -> pd.Timestamp:
    """Convert SMARD millisecond timestamp to UTC Timestamp."""
    return pd.Timestamp(ts_ms, unit="ms", tz="UTC").tz_convert("Europe/Berlin").tz_localize(None)


def fetch_smard_series(filter_name: str,
                        start: str,
                        end: str,
                        region: str = "DE") -> pd.Series:
    """
    Fetch a single SMARD data series and return as daily pd.Series.

    Parameters
    ----------
    filter_name : str
        One of: day_ahead_price, wind_onshore, wind_offshore, solar, load
    start, end : str
        Date range (YYYY-MM-DD)
    region : str
        Usually 'DE'

    Returns
    -------
    pd.Series with DatetimeIndex (daily average), values in native units
    """
    fid = FILTERS.get(filter_name)
    if fid is None:
        logger.error(f"Unknown SMARD filter: {filter_name}")
        return pd.Series(dtype=float)

    resolution = "hour"
    index_url  = f"{BASE_URL}/{fid}/{region}/index_{resolution}.json"

    try:
        resp = requests.get(index_url, timeout=30)
        resp.raise_for_status()
        timestamps = resp.json().get("timestamps", [])
    except Exception as e:
        logger.warning(f"SMARD index fetch failed ({filter_name}): {e}")
        return pd.Series(dtype=float)

    if not timestamps:
        return pd.Series(dtype=float)

    # Filter timestamps to requested date range
    start_ts = int(pd.Timestamp(start).timestamp() * 1000)
    end_ts   = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp() * 1000)
    relevant = [ts for ts in timestamps if start_ts <= ts <= end_ts]

    if not relevant:
        logger.warning(f"SMARD: no data found for {filter_name} in {start}–{end}")
        return pd.Series(dtype=float)

    all_points = []
    for ts in relevant:
        data_url = f"{BASE_URL}/{fid}/{region}/{fid}_{region}_{resolution}_{ts}.json"
        try:
            r = requests.get(data_url, timeout=30)
            r.raise_for_status()
            series = r.json().get("series", [])
            for point in series:
                if len(point) == 2 and point[1] is not None:
                    all_points.append({
                        "dt":    _ts_to_dt(point[0]),
                        "value": float(point[1]),
                    })
            time.sleep(0.1)   # Polite rate limiting
        except Exception as e:
            logger.debug(f"SMARD chunk failed ({ts}): {e}")
            continue

    if not all_points:
        return pd.Series(dtype=float)

    df = pd.DataFrame(all_points).set_index("dt")
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # Resample to daily
    daily = df["value"].resample("D").mean()
    daily = daily.loc[start:end]
    daily.name = filter_name

    logger.info(f"SMARD {filter_name}: {len(daily)} daily observations "
                f"({daily.index.min().date()} → {daily.index.max().date()})")
    return daily


def fetch_german_power_data(start: str, end: str) -> pd.DataFrame:
    """
    Fetch all German power market data from SMARD:
    day-ahead prices, wind (on+offshore), solar.

    Returns a daily DataFrame with columns:
      price_DE_smard, wind_onshore, wind_offshore, solar_actual,
      total_wind_actual, renewable_actual
    """
    logger.info("Fetching SMARD German power market data...")

    price    = fetch_smard_series("day_ahead_price", start, end)
    wind_on  = fetch_smard_series("wind_onshore",    start, end)
    wind_off = fetch_smard_series("wind_offshore",   start, end)
    solar    = fetch_smard_series("solar",           start, end)

    df = pd.DataFrame({
        "price_DE":       price,
        "wind_onshore":   wind_on,
        "wind_offshore":  wind_off,
        "solar_actual":   solar,
    })

    # Derived columns
    df["wind_actual"]     = df["wind_onshore"].fillna(0) + df["wind_offshore"].fillna(0)
    df["renewable_actual"] = df["wind_actual"] + df["solar_actual"].fillna(0)

    # Simple wind forecast: 3-day rolling average of actuals as naive forecast
    df["wind_forecast"]   = df["wind_actual"].rolling(3, min_periods=1).mean()
    df["solar_forecast"]  = df["solar_actual"].rolling(3, min_periods=1).mean()

    # Convert generation from MWh to GWh for consistency
    for col in ["wind_onshore","wind_offshore","solar_actual",
                "wind_actual","renewable_actual","wind_forecast","solar_forecast"]:
        if col in df.columns:
            df[col] = df[col] / 1000.0   # MWh → GWh

    logger.info(f"SMARD power data: {len(df)} rows, "
                f"{df['price_DE'].notna().sum()} price points")
    return df
