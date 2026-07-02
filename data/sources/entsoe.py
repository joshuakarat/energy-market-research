"""
ENTSO-E Transparency Platform Data Source
==========================================
Fetches European electricity day-ahead prices and generation data.

Registration: https://transparency.entsoe.eu  (free, API key via email request)
Library:      pip install entsoe-py

Provides:
  - Day-ahead electricity prices (€/MWh) for multiple countries
  - Wind and solar generation forecasts vs actuals
  - Total load actuals and forecasts
"""

import pandas as pd
import logging
import time
from typing import Dict, Iterable, Optional

logger = logging.getLogger(__name__)


class ENTSOEClient:
    """Client for ENTSO-E Transparency Platform."""

    AREA_CODES: Dict[str, str] = {
        "DE": "DE_LU",
        "FR": "FR",
        "NL": "NL",
        "BE": "BE",
        "IT": "IT_NORD",
        "GB": "GB",
        "ES": "ES",
    }

    def __init__(self, api_key: str, allow_demo_fallback: bool = True):
        self.api_key = api_key
        self.allow_demo_fallback = allow_demo_fallback
        self.is_demo = api_key in ("DEMO", "", None)
        self._client = None

        if not self.is_demo:
            try:
                from entsoe import EntsoePandasClient
                self._client = EntsoePandasClient(api_key=api_key)
                logger.info("ENTSO-E: Live client initialised")
            except ImportError:
                msg = "entsoe-py not installed. pip install entsoe-py"
                if not self.allow_demo_fallback:
                    raise RuntimeError(msg)
                logger.warning(msg)
                self.is_demo = True
            except Exception as e:
                if not self.allow_demo_fallback:
                    raise RuntimeError(f"ENTSO-E client init failed: {e}") from e
                logger.warning(f"ENTSO-E client init failed: {e}. Using demo data.")
                self.is_demo = True

    # ── Day-Ahead Prices ──────────────────────────────────────────────

    def fetch_day_ahead_prices(self, country: str,
                                start: str, end: str) -> pd.Series:
        """
        Fetch daily average day-ahead electricity prices.
        Returns pd.Series with DatetimeIndex, values in €/MWh.
        """
        if self.is_demo:
            if not self.allow_demo_fallback:
                raise RuntimeError("ENTSO-E API key is not configured")
            return self._demo_prices(country, start, end)

        area = self.AREA_CODES.get(country, country)
        try:
            prices = self._query_day_ahead_chunked(area, start, end)
            if prices.empty:
                raise RuntimeError("empty ENTSO-E price response")
            daily = prices.resample("D").mean()
            daily.index = daily.index.tz_convert("Europe/Brussels").tz_localize(None).normalize()
            daily = daily.loc[start:end]
            daily.name = f"price_{country}"
            logger.info(
                "ENTSO-E %s day-ahead prices: %s rows, %.0f%% coverage",
                country,
                len(daily),
                daily.notna().mean() * 100,
            )
            return daily
        except Exception as ex:
            if not self.allow_demo_fallback:
                raise RuntimeError(f"ENTSO-E prices failed for {country}: {ex}") from ex
            logger.warning(f"ENTSO-E prices failed for {country}: {ex}")
            return self._demo_prices(country, start, end)

    def fetch_all_country_prices(
        self,
        start: str,
        end: str,
        countries: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """Fetch daily day-ahead prices for configured European power markets."""
        countries = list(countries or ["DE", "FR", "NL", "BE", "IT"])
        dfs = {}
        coverage = {}
        for country in countries:
            s = self.fetch_day_ahead_prices(country, start, end)
            col = "price_DE_entsoe" if country == "DE" else f"price_{country}"
            dfs[col] = s
            coverage[country] = float(s.notna().mean()) if len(s) else 0.0
            time.sleep(0.25)

        df = pd.DataFrame(dfs)
        df.attrs["coverage"] = coverage
        return df

    def _query_day_ahead_chunked(self, area: str, start: str, end: str) -> pd.Series:
        """Query ENTSO-E in annual chunks to avoid API document-size limits."""
        start_ts = pd.Timestamp(start, tz="Europe/Brussels")
        end_ts = pd.Timestamp(end, tz="Europe/Brussels") + pd.Timedelta(days=1)
        chunks = []
        current = start_ts
        while current < end_ts:
            chunk_end = min(
                pd.Timestamp(year=current.year + 1, month=1, day=1, tz="Europe/Brussels"),
                end_ts,
            )
            chunk = self._client.query_day_ahead_prices(area, start=current, end=chunk_end)
            if chunk is not None and len(chunk):
                chunks.append(chunk)
            current = chunk_end
            time.sleep(0.25)
        if not chunks:
            return pd.Series(dtype=float)
        out = pd.concat(chunks).sort_index()
        out = out[~out.index.duplicated(keep="last")]
        return out.astype(float)

    # ── Wind and Solar Generation ──────────────────────────────────────

    def fetch_wind_solar(self, country: str,
                          start: str, end: str) -> pd.DataFrame:
        """
        Fetch wind + solar actual generation and day-ahead forecasts.
        Returns daily aggregated DataFrame.
        """
        if self.is_demo:
            if not self.allow_demo_fallback:
                raise RuntimeError("ENTSO-E API key is not configured")
            return self._demo_renewables(country, start, end)

        area = self.AREA_CODES.get(country, country)
        try:
            s = pd.Timestamp(start, tz="Europe/Brussels")
            e = pd.Timestamp(end,   tz="Europe/Brussels")

            # Actual realised generation. Do not use
            # query_wind_and_solar_forecast here: that endpoint returns
            # forecasts, not realised metered generation.
            actual = self._to_daily_generation(
                self._query_actual_generation(area, s, e)
            )

            # Day-ahead wind/solar forecast for the same production types.
            fcast = self._to_daily_generation(
                self._client.query_wind_and_solar_forecast(
                    area, start=s, end=e, psr_type=None
                )
            )

            df = pd.DataFrame({
                "wind_actual":   self._sum_generation(actual, ["Wind Onshore", "Wind Offshore"]),
                "solar_actual":  self._sum_generation(actual, ["Solar"]),
                "wind_forecast": self._sum_generation(fcast, ["Wind Onshore", "Wind Offshore"]),
                "solar_forecast": self._sum_generation(fcast, ["Solar"]),
            })
            df.index = pd.to_datetime(df.index).normalize()
            return df.sort_index().ffill(limit=3).fillna(0)

        except Exception as ex:
            if not self.allow_demo_fallback:
                raise RuntimeError(f"ENTSO-E renewables failed for {country}: {ex}") from ex
            logger.warning(f"ENTSO-E renewables failed for {country}: {ex}")
            return self._demo_renewables(country, start, end)

    def _query_actual_generation(
        self,
        area: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        """
        Query realised generation by production type across entsoe-py versions.

        entsoe-py has exposed this under slightly different method names over
        time. ``query_generation`` is the installed client's actual generation
        endpoint; newer versions may also expose explicit
        ``query_actual_generation_per_production_type`` naming.
        """
        for method_name in [
            "query_actual_generation_per_production_type",
            "query_generation_per_production_type",
            "query_generation",
        ]:
            method = getattr(self._client, method_name, None)
            if method is not None:
                return method(area, start=start, end=end, psr_type=None)
        raise AttributeError("No ENTSO-E actual generation endpoint available")

    @staticmethod
    def _to_daily_generation(data) -> pd.DataFrame:
        """Convert ENTSO-E generation response to daily, timezone-naive columns."""
        if data is None or len(data) == 0:
            return pd.DataFrame()
        frame = data.to_frame() if isinstance(data, pd.Series) else data.copy()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [
                " ".join(str(part) for part in col if str(part) != "")
                for col in frame.columns
            ]
        else:
            frame.columns = [str(col) for col in frame.columns]

        daily = frame.resample("D").mean(numeric_only=True)
        idx = pd.to_datetime(daily.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("Europe/Brussels").tz_localize(None)
        daily.index = idx.normalize()
        return daily

    @staticmethod
    def _sum_generation(frame: pd.DataFrame, labels: list[str]) -> pd.Series:
        """Sum all columns whose label contains one of the requested ENTSO-E types."""
        if frame.empty:
            return pd.Series(dtype=float)
        matches = [
            col for col in frame.columns
            if any(label.lower() in str(col).lower() for label in labels)
        ]
        if not matches:
            return pd.Series(0.0, index=frame.index, dtype=float)
        return frame[matches].sum(axis=1, min_count=1)

    # ── Demo Data ──────────────────────────────────────────────────────

    def _demo_prices(self, country: str,
                     start: str, end: str) -> pd.Series:
        from data.synthetic import generate_all_data
        data = generate_all_data(start, end)
        col  = f"price_{country}"
        if col in data["power"].columns:
            return data["power"][col]
        return data["power"]["price_DE"]

    def _demo_renewables(self, country: str,
                          start: str, end: str) -> pd.DataFrame:
        from data.synthetic import generate_all_data
        data = generate_all_data(start, end)
        return data["power"][["wind_actual", "solar_actual",
                               "wind_forecast", "solar_forecast"]]
