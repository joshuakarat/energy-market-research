"""
Weather and Commodities Data Sources
======================================
Weather:     Open-Meteo (free, no API key)
Commodities: Yahoo Finance, with optional calibrated demo fill for missing periods
"""

import requests
import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def _date_or_none(value) -> str | None:
    """JSON-friendly date string for optional market-data coverage metadata."""
    if value is None or pd.isna(value):
        return None
    return str(pd.Timestamp(value).date())


# ══════════════════════════════════════════════════════════════
# WEATHER — Open-Meteo
# ══════════════════════════════════════════════════════════════

class WeatherClient:
    BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
    HDD_BASE = 15.5

    CITIES: Dict[str, Dict] = {
        "Berlin":    {"lat": 52.52, "lon": 13.40, "weight": 0.40},
        "Paris":     {"lat": 48.85, "lon":  2.35, "weight": 0.30},
        "Amsterdam": {"lat": 52.37, "lon":  4.90, "weight": 0.30},
    }

    def fetch_weighted_hdd(
        self,
        start: str,
        end: str,
        allow_synthetic_fallback: bool = True,
    ) -> pd.DataFrame:
        city_data = {}
        for city, params in self.CITIES.items():
            try:
                df = self._fetch_city(params["lat"], params["lon"], start, end)
                if df is not None and not df.empty:
                    city_data[city] = {"data": df, "weight": params["weight"]}
                    logger.info(f"Weather: fetched {city} ({len(df)} days)")
            except Exception as e:
                logger.warning(f"Weather {city} failed: {e}")

        if not city_data:
            if not allow_synthetic_fallback:
                raise RuntimeError("Open-Meteo returned no usable city data")
            logger.warning("Weather: all cities failed — using synthetic")
            return self._synthetic_weather(start, end)

        # Weighted average across cities
        dates = next(iter(city_data.values()))["data"].index
        weighted_temp = pd.Series(0.0, index=dates)
        weighted_wind = pd.Series(0.0, index=dates)
        total_weight  = 0.0

        for city, info in city_data.items():
            df     = info["data"].reindex(dates).ffill()
            w      = info["weight"]
            t_col  = next((c for c in df.columns if "temperature" in c), None)
            ws_col = next((c for c in df.columns if "wind" in c), None)
            if t_col:
                weighted_temp += df[t_col].fillna(df[t_col].mean()) * w
                total_weight  += w
            if ws_col:
                weighted_wind += df[ws_col].fillna(0) * w

        if total_weight > 0:
            weighted_temp /= total_weight

        hdd          = np.maximum(0, self.HDD_BASE - weighted_temp)
        seasonal_avg = self._seasonal_avg(hdd)
        anomaly      = (hdd - seasonal_avg) / (seasonal_avg.std() + 1e-9)

        return pd.DataFrame({
            "temperature":   weighted_temp,
            "wind_speed":    weighted_wind,
            "hdd":           hdd,
            "hdd_seasonal":  seasonal_avg,
            "hdd_anomaly":   anomaly,
        })

    def _fetch_city(self, lat, lon, start, end) -> Optional[pd.DataFrame]:
        params = {
            "latitude":          lat,
            "longitude":         lon,
            "start_date":        start,
            "end_date":          end,
            "daily":             "temperature_2m_mean,wind_speed_10m_max",
            "temperature_unit":  "celsius",
            "wind_speed_unit":   "ms",
            "timezone":          "Europe/Berlin",
        }
        resp = requests.get(self.BASE_URL, params=params, timeout=30)
        resp.raise_for_status()
        daily = resp.json().get("daily", {})
        if not daily or "time" not in daily:
            return None
        df = pd.DataFrame(daily)
        df["time"] = pd.to_datetime(df["time"])
        return df.set_index("time")

    def _seasonal_avg(self, hdd: pd.Series) -> pd.Series:
        return hdd.groupby(hdd.index.dayofyear).transform("mean")

    def _synthetic_weather(self, start, end):
        from data.synthetic import generate_all_data
        return generate_all_data(start, end)["weather"]


# ══════════════════════════════════════════════════════════════
# COMMODITIES — Yahoo Finance + calibrated synthetic fill
# ══════════════════════════════════════════════════════════════

class CommoditiesClient:
    """
    Fetches TTF gas and EUA carbon prices.

    Yahoo Finance TTF=F has data from ~Oct 2020 onwards.
    For 2018–2020, we fill with calibrated synthetic prices
    that match the known historical range for that period:
      2018: TTF ~20 EUR/MWh, EUA ~16 EUR/t
      2019: TTF ~14 EUR/MWh, EUA ~25 EUR/t
      2020: TTF ~9 EUR/MWh,  EUA ~25 EUR/t (COVID demand collapse)
    This gives a complete 7-year dataset for the backtest.
    """

    # Known historical price benchmarks for calibration
    TTF_KNOWN = {
        2018: (20.0, 4.0),    # (mean, std)
        2019: (14.0, 3.0),
        2020: (9.0,  2.5),
        2021: (50.0, 25.0),
        2022: (130.0, 70.0),
        2023: (45.0, 12.0),
        2024: (35.0, 8.0),
    }
    EUA_KNOWN = {
        2018: (16.0,  3.0),
        2019: (25.0,  4.0),
        2020: (25.0,  5.0),
        2021: (50.0,  10.0),
        2022: (75.0,  15.0),
        2023: (85.0,  15.0),
        2024: (65.0,  12.0),
    }

    def fetch_all(
        self,
        start: str,
        end: str,
        allow_synthetic_fill: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch TTF and EUA prices.

        ``allow_synthetic_fill=True`` keeps the public demo complete by filling
        long missing Yahoo Finance periods with calibrated synthetic prices.
        Serious research runs should pass ``False``; then only observed prices
        plus a short market-calendar forward-fill are used.
        """
        dates = pd.date_range(start, end, freq="D")

        ttf_raw    = self._fetch_yahoo("TTF=F", start, end, "ttf_price")
        carbon_raw = self._fetch_yahoo("CO2.L", start, end, "carbon_price")

        # CO2.L starts later than the gas series. In real-data mode, that
        # shorter observed history is valid and preferable to a failed proxy.
        carbon_daily = carbon_raw.reindex(dates)
        if carbon_raw.empty:
            carbon_raw = self._fetch_yahoo("EMISS.L", start, end, "carbon_price")

        ttf_daily = ttf_raw.reindex(dates)
        carbon_daily = carbon_raw.reindex(dates)
        ttf_observed = ttf_daily.notna()
        carbon_observed = carbon_daily.notna()
        coverage = {
            "ttf": float(ttf_daily.notna().mean()),
            "carbon": float(carbon_daily.notna().mean()),
            "ttf_observed_start": _date_or_none(ttf_raw.dropna().index.min()),
            "ttf_observed_end": _date_or_none(ttf_raw.dropna().index.max()),
            "carbon_observed_start": _date_or_none(carbon_raw.dropna().index.min()),
            "carbon_observed_end": _date_or_none(carbon_raw.dropna().index.max()),
        }

        if allow_synthetic_fill:
            # Fill missing periods with calibrated synthetic data for demo continuity.
            ttf = self._fill_missing(ttf_raw, "ttf_price", dates)
            carbon = self._fill_missing(carbon_raw, "carbon_price", dates)
            synthetic_counts = {
                "ttf": int(ttf_daily.isna().sum()),
                "carbon": int(carbon_daily.isna().sum()),
            }
        else:
            # Forward-fill only short non-trading gaps such as weekends/holidays.
            # Long historical gaps remain NaN and naturally drop out of analysis.
            ttf = ttf_daily.ffill(limit=3)
            carbon = carbon_daily.ffill(limit=3)
            synthetic_counts = {"ttf": 0, "carbon": 0}

        coverage.update({
            "ttf_effective_start": _date_or_none(ttf.dropna().index.min()),
            "ttf_effective_end": _date_or_none(ttf.dropna().index.max()),
            "carbon_effective_start": _date_or_none(carbon.dropna().index.min()),
            "carbon_effective_end": _date_or_none(carbon.dropna().index.max()),
        })

        df = pd.DataFrame({"ttf_price": ttf, "carbon_price": carbon},
                           index=dates)
        df["ttf_log_return"] = np.log(df["ttf_price"] / df["ttf_price"].shift(1))
        df["ttf_observed"] = ttf_observed.astype(bool)
        df["carbon_observed"] = carbon_observed.astype(bool)

        logger.info(
            "Yahoo coverage before fills: TTF %.0f%%, EUA %.0f%%",
            coverage["ttf"] * 100,
            coverage["carbon"] * 100,
        )
        if allow_synthetic_fill:
            logger.info("Commodity demo fill enabled for long missing periods")

        df.attrs["coverage"] = coverage
        df.attrs["synthetic_fill_counts"] = synthetic_counts
        df.attrs["synthetic_fill_used"] = any(v > 0 for v in synthetic_counts.values())
        df.attrs["allow_synthetic_fill"] = allow_synthetic_fill
        return df.ffill(limit=3)

    def _fetch_yahoo(self, ticker: str, start: str, end: str,
                     col_name: str) -> pd.Series:
        try:
            import yfinance as yf
            raw = yf.download(ticker, start=start, end=end,
                              progress=False, auto_adjust=True)
            if raw.empty:
                raw = self._fetch_yahoo_max_history(yf, ticker, start, end)
            if raw.empty:
                return pd.Series(dtype=float)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            price = raw["Close"].squeeze()
            if isinstance(price, pd.DataFrame):
                price = price.iloc[:, 0]
            price.index = pd.to_datetime(price.index).normalize()
            price.name  = col_name
            return price
        except Exception as e:
            logger.warning(f"Yahoo Finance {ticker} failed: {e}")
            return pd.Series(dtype=float)

    def _fetch_yahoo_max_history(self, yf, ticker: str, start: str, end: str) -> pd.DataFrame:
        """
        Some Yahoo tickers reject early start dates if the instrument listed
        later. A max-history retry keeps the data real while accepting a shorter
        effective sample.
        """
        try:
            raw = yf.download(ticker, period="max", progress=False, auto_adjust=True)
            if raw.empty:
                return raw
            raw.index = pd.to_datetime(raw.index).normalize()
            return raw.loc[start:end]
        except Exception:
            return pd.DataFrame()

    def _fill_missing(self, series: pd.Series, col_name: str,
                      full_dates: pd.DatetimeIndex) -> pd.Series:
        """
        Fill missing values with calibrated synthetic data.
        Uses known historical statistics per year to generate realistic prices.
        """
        known = self.TTF_KNOWN if "ttf" in col_name else self.EUA_KNOWN

        # Reindex to full date range
        result = series.reindex(full_dates)

        # Fill missing by year using calibrated OU process
        rng = np.random.default_rng(142 if "ttf" in col_name else 242)
        for year in range(full_dates.year.min(), full_dates.year.max() + 1):
            year_mask  = full_dates.year == year
            missing    = result[year_mask].isna()
            if not missing.any():
                continue

            mean, std = known.get(year, (20.0, 5.0))
            n_miss    = missing.sum()

            # Ornstein-Uhlenbeck process calibrated to year's mean/std
            prices = np.zeros(n_miss)
            prices[0] = mean
            theta, sigma = 0.05, std * 0.1
            for i in range(1, n_miss):
                prices[i] = (prices[i-1]
                             + theta * (mean - prices[i-1])
                             + rng.normal(0, sigma))
            prices = np.maximum(prices, 1.0)

            fill_idx = full_dates[year_mask][missing.values]
            result.loc[fill_idx] = prices

        return result
