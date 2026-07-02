"""
Master Data Pipeline
====================
Orchestrates all data sources with the following priority:

  GIE AGSI+/ALSI → Real European gas storage and LNG (key: configured)
  SMARD           → Real German power prices + renewables (no key needed)
  Open-Meteo      → Real European weather / HDD (no key needed)
  Yahoo Finance   → Real TTF gas + EUA carbon futures (no key needed)
  ENTSO-E         → Real multi-country power prices (key configured)
  Synthetic       → Optional demo fallback when real sources fail

Data status is tracked and reported so the dashboard can show clearly
which signals are running on real data vs. synthetic fallback.

Usage:
    python -m data.pipeline             # Incremental update
    python -m data.pipeline --refresh   # Full refresh from scratch
"""

import pandas as pd
import numpy as np
import os, json, logging, argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class DataPipeline:

    def __init__(self, config=None, allow_synthetic_fallback: Optional[bool] = None):
        if config is None:
            import config as cfg
            config = cfg
        self.cfg   = config
        self.cache = Path(config.CACHE_DIR)
        self.cache.mkdir(parents=True, exist_ok=True)
        if allow_synthetic_fallback is None:
            allow_synthetic_fallback = getattr(config, "ALLOW_SYNTHETIC_FALLBACK", True)
        self.allow_synthetic_fallback = bool(allow_synthetic_fallback)

        # Data source status tracking
        self.data_status = {
            "storage":    "pending",
            "lng":        "pending",
            "weather":    "pending",
            "ttf":        "pending",
            "carbon":     "pending",
            "power_DE":   "pending",
            "power_FR":   "pending",
            "power_NL":   "pending",
            "power_BE":   "pending",
            "power_IT":   "pending",
            "renewables": "pending",
        }
        self.data_coverage = {}

        # Initialise clients
        from data.sources.gie import GIEClient
        from data.sources.entsoe import ENTSOEClient
        from data.sources.weather_commodities import WeatherClient, CommoditiesClient
        from data.sources.smard import fetch_german_power_data

        self.gie         = GIEClient(config.GIE_API_KEY)
        self.entsoe      = ENTSOEClient(
            config.ENTSOE_API_KEY,
            allow_demo_fallback=self.allow_synthetic_fallback,
        )
        self.weather_cli = WeatherClient()
        self.commodities = CommoditiesClient()
        self.smard_fetch = fetch_german_power_data

        live_gie = config.GIE_API_KEY not in ("DEMO", "", None)
        logger.info("=" * 55)
        logger.info(f"  GIE API key:   {'✓ LIVE' if live_gie else '✗ DEMO (synthetic fallback)'}")
        logger.info(f"  ENTSO-E key:   {'✓ LIVE' if config.ENTSOE_API_KEY not in ('DEMO','',None) else '✗ DEMO (SMARD substitute)'}")
        logger.info(f"  SMARD:         ✓ Free (German power + renewables)")
        logger.info(f"  Open-Meteo:    ✓ Free (weather / HDD)")
        logger.info(f"  Yahoo Finance: ✓ Free (TTF, EUA carbon)")
        logger.info(f"  Fallback mode: {'synthetic demo fallback allowed' if self.allow_synthetic_fallback else 'REAL-ONLY (fail on synthetic fallback)'}")
        logger.info("=" * 55)

    # ── Public ──────────────────────────────────────────────────────────

    def run(self, start: Optional[str] = None,
            end: Optional[str] = None,
            force_refresh: bool = False) -> pd.DataFrame:
        import config as cfg
        start = start or cfg.DATA_START
        end   = end   or cfg.DATA_END

        cache_path = self.cache / "master.parquet"
        status_path = self.cache / "data_status.json"

        # Incremental: only fetch missing dates
        if cache_path.exists() and not force_refresh:
            cached = pd.read_parquet(cache_path)
            last   = cached.index.max()
            if last >= pd.Timestamp(end) - timedelta(days=1):
                logger.info(f"Cache is current (last: {last.date()})")
                self._load_status(status_path)
                if not self.allow_synthetic_fallback:
                    self._assert_real_only_status()
                cached = self._clean(cached)
                return cached
            start = (last + timedelta(days=1)).strftime("%Y-%m-%d")
            logger.info(f"Incremental update from {start}")

        logger.info(f"Fetching data: {start} → {end}")

        # ── GIE: Storage ──────────────────────────────────────────────
        logger.info("  [1/5] GIE AGSI+ — European gas storage...")
        try:
            storage = self.gie.fetch_storage_aggregate(start, end)
            is_real = (not storage.empty and
                       "storage_pct" in storage.columns and
                       storage["storage_pct"].notna().sum() > 100 and
                       self.cfg.GIE_API_KEY not in ("DEMO","",None))
            if is_real:
                self.data_status["storage"] = "real"
            else:
                storage = self._fallback_or_raise(
                    "GIE storage",
                    "missing or insufficient live AGSI+ observations",
                    lambda: storage,
                )
                self.data_status["storage"] = "synthetic"
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            storage = self._fallback_or_raise(
                "GIE storage",
                f"fetch failed: {e}",
                lambda: self._synthetic_storage(start, end),
            )
            self.data_status["storage"] = "synthetic"

        # ── GIE: LNG ─────────────────────────────────────────────────
        logger.info("  [2/5] GIE ALSI — LNG terminal send-out...")
        try:
            lng = self.gie.fetch_lng_sendout(start, end)
            is_real = (not lng.empty and
                       "sendout" in lng.columns and
                       lng["sendout"].notna().sum() > 100 and
                       self.cfg.GIE_API_KEY not in ("DEMO","",None))
            if is_real:
                self.data_status["lng"] = "real"
            else:
                lng = self._fallback_or_raise(
                    "GIE LNG",
                    "missing or insufficient live ALSI observations",
                    lambda: lng,
                )
                self.data_status["lng"] = "synthetic"
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            lng = self._fallback_or_raise(
                "GIE LNG",
                f"fetch failed: {e}",
                lambda: self._synthetic_lng(start, end),
            )
            self.data_status["lng"] = "synthetic"

        # ── Open-Meteo: Weather ───────────────────────────────────────
        logger.info("  [3/5] Open-Meteo — European temperature / HDD...")
        try:
            weather = self.weather_cli.fetch_weighted_hdd(
                start,
                end,
                allow_synthetic_fallback=self.allow_synthetic_fallback,
            )
            self.data_status["weather"] = "real"
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            weather = self._fallback_or_raise(
                "Open-Meteo weather",
                f"fetch failed: {e}",
                lambda: self._synthetic_weather(start, end),
            )
            self.data_status["weather"] = "synthetic"

        # ── Yahoo Finance: Commodities ────────────────────────────────
        logger.info("  [4/5] Yahoo Finance — TTF gas + EUA carbon...")
        try:
            commodities = self.commodities.fetch_all(
                start,
                end,
                allow_synthetic_fill=self.allow_synthetic_fallback,
            )
            if commodities.empty or commodities["ttf_price"].isna().all():
                raise ValueError("Empty Yahoo Finance response")
            if commodities["carbon_price"].isna().all():
                raise ValueError("No real EUA carbon price observations available")
            coverage = commodities.attrs.get("coverage", {})
            for key, value in coverage.items():
                self.data_coverage[key] = value
            fill_counts = commodities.attrs.get("synthetic_fill_counts", {})
            self.data_coverage["ttf_synthetic_filled_days"] = fill_counts.get("ttf", 0)
            self.data_coverage["carbon_synthetic_filled_days"] = fill_counts.get("carbon", 0)
            status_str = (
                "real+synthetic_fill"
                if commodities.attrs.get("synthetic_fill_used", False)
                else "real"
            )
            self.data_status["ttf"] = status_str
            self.data_status["carbon"] = status_str
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            commodities = self._fallback_or_raise(
                "Yahoo commodity prices",
                f"fetch failed: {e}",
                lambda: self._synthetic_commodities(start, end),
            )
            self.data_status["ttf"]    = "synthetic"
            self.data_status["carbon"] = "synthetic"

        # ── SMARD: German Power + Renewables ─────────────────────────
        logger.info("  [5/5] SMARD — German power prices + renewables...")
        try:
            smard = self.smard_fetch(start, end)
            if smard.empty or smard["price_DE"].isna().all():
                raise ValueError("Empty SMARD response")
            self.data_status["power_DE"]   = "real"
            self.data_status["renewables"] = "real"
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            smard = self._fallback_or_raise(
                "SMARD power/renewables",
                f"fetch failed: {e}",
                lambda: self._synthetic_power(start, end, commodities),
            )
            self.data_status["power_DE"]   = "synthetic"
            self.data_status["renewables"] = "synthetic"

        # ── ENTSO-E: Multi-country power prices ──────────────────────
        entsoe_power = None
        entsoe_countries = list(getattr(self.cfg, "ENTSOE_AREAS", {
            "DE": "DE_LU", "FR": "FR", "NL": "NL", "BE": "BE", "IT": "IT_NORD",
        }).keys())
        if self.cfg.ENTSOE_API_KEY not in ("DEMO", "", None):
            logger.info("  [+] ENTSO-E — multi-country power prices...")
            try:
                entsoe_power = self.entsoe.fetch_all_country_prices(
                    start,
                    end,
                    countries=entsoe_countries,
                )
                coverage = entsoe_power.attrs.get("coverage", {})
                required = ["DE", "FR", "NL", "BE", "IT"]
                missing = [
                    c for c in required
                    if c in entsoe_countries and coverage.get(c, 0.0) < 0.50
                ]
                if missing:
                    raise RuntimeError(
                        "insufficient ENTSO-E coverage for " + ", ".join(missing)
                    )
                for country, pct in coverage.items():
                    self.data_status[f"power_{country}"] = "real" if pct >= 0.50 else "partial"
                    self.data_coverage[f"power_{country}"] = pct
                self.data_coverage["power_DE_source"] = (
                    "ENTSO-E primary, SMARD retained as cross-check"
                    if coverage.get("DE", 0.0) >= 0.50
                    else "SMARD"
                )
            except Exception as e:
                if not self.allow_synthetic_fallback:
                    raise RuntimeError(f"ENTSO-E power prices unavailable: {e}") from e
                logger.warning(f"ENTSO-E failed: {e}; SMARD-only demo mode continues")
                for country in entsoe_countries:
                    if country != "DE":
                        self.data_status[f"power_{country}"] = "synthetic"
        elif not self.allow_synthetic_fallback:
            raise RuntimeError("Real-only data mode requires ENTSO-E_API_KEY")
        else:
            for country in entsoe_countries:
                if country != "DE":
                    self.data_status[f"power_{country}"] = "synthetic"

        # ── Merge ──────────────────────────────────────────────────────
        logger.info("  Merging all sources...")
        master = self._merge(storage, lng, weather, commodities, smard, entsoe_power)
        master = self._prefer_entsoe_power(master)
        master = self._clean(master)
        master = self._validate(master)

        # Append to cache
        if cache_path.exists() and not force_refresh:
            old    = pd.read_parquet(cache_path)
            master = pd.concat([old, master]).sort_index()
            master = master[~master.index.duplicated(keep="last")]

        master.to_parquet(cache_path)
        self._save_status(status_path)
        self._save_metadata(master)
        logger.info(f"Pipeline complete: {len(master):,} rows, {len(master.columns)} columns")
        return master

    def load(self) -> pd.DataFrame:
        path = self.cache / "master.parquet"
        if path.exists():
            self._load_status(self.cache / "data_status.json")
            return pd.read_parquet(path)
        return self.run()

    def get_data_status(self) -> dict:
        """Return dict showing which signals use real vs synthetic data."""
        return self.data_status.copy()

    def get_data_coverage(self) -> dict:
        """Return source coverage diagnostics for metadata and dashboards."""
        return self.data_coverage.copy()

    def _fallback_or_raise(
        self,
        source: str,
        reason: str,
        fallback_factory: Callable[[], pd.DataFrame],
    ) -> pd.DataFrame:
        if not self.allow_synthetic_fallback:
            raise RuntimeError(
                f"Real-only data mode: {source} unavailable ({reason}). "
                "Provide live credentials/source access, or enable synthetic "
                "fallback only for demo/test runs."
            )
        logger.warning("%s unavailable (%s). Using synthetic demo fallback.", source, reason)
        return fallback_factory()

    def _assert_real_only_status(self) -> None:
        non_real = {
            source: status
            for source, status in self.data_status.items()
            if status != "real"
        }
        if non_real:
            details = ", ".join(f"{k}={v}" for k, v in non_real.items())
            raise RuntimeError(
                "Real-only data mode requested, but cached data is not fully "
                f"real-only ({details}). Run with live credentials and "
                "`--refresh --real-only`, or use demo fallback mode."
            )

    # ── Merge ────────────────────────────────────────────────────────

    def _merge(self, storage, lng, weather, commodities,
               smard, entsoe_power=None) -> pd.DataFrame:

        def prep(df, prefix=""):
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.copy()
            df.index = pd.to_datetime(df.index).normalize()
            if prefix:
                df.columns = [f"{prefix}_{c}" if not c.startswith(prefix)
                              else c for c in df.columns]
            return df

        frames = {
            "storage":    prep(storage),
            "lng":        prep(lng, "lng"),
            "weather":    prep(weather, "wx"),
            "commodities": prep(commodities),
            "smard":      prep(smard),
        }
        if entsoe_power is not None:
            frames["entsoe"] = prep(entsoe_power)

        # Union index from all sources
        all_idx = pd.DatetimeIndex([])
        for df in frames.values():
            if not df.empty:
                all_idx = all_idx.union(df.index)

        master = pd.DataFrame(index=all_idx.sort_values())
        for df in frames.values():
            if not df.empty:
                master = master.join(df, how="left")
        return master

    def _prefer_entsoe_power(self, master: pd.DataFrame) -> pd.DataFrame:
        """Use ENTSO-E German prices as primary while retaining SMARD cross-check."""
        master = master.copy()
        if "price_DE_entsoe" in master.columns:
            if "price_DE" in master.columns:
                master["price_DE_smard"] = master["price_DE"]
                master["price_DE"] = master["price_DE_entsoe"].combine_first(master["price_DE"])
            else:
                master["price_DE"] = master["price_DE_entsoe"]
        return master

    # ── Clean / Validate ─────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.ffill(limit=3).dropna(how="all")
        price_like = [
            c for c in df.columns
            if ("price" in c or "ttf" in c)
            and not c.endswith("_observed")
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        for col in price_like:
            if df[col].notna().sum() > 20:
                mu, sg = df[col].mean(), df[col].std()
                df[col] = df[col].clip(mu - 6*sg, mu + 6*sg)
        if "storage_pct" in df.columns:
            df["storage_pct"] = df["storage_pct"].clip(0, 1)
            seasonal_avg, deviation = self._historical_storage_baseline(df["storage_pct"])
            df["seasonal_avg"] = seasonal_avg
            df["deviation"] = deviation
        return df

    def _historical_storage_baseline(self, storage_pct: pd.Series) -> tuple[pd.Series, pd.Series]:
        """
        Build storage seasonal baseline using only observations available before
        each date. This avoids leaking future years into historical signals.
        """
        storage_pct = storage_pct.astype(float).sort_index()
        seasonal_avg = pd.Series(np.nan, index=storage_pct.index, dtype=float)
        seasonal_std = pd.Series(np.nan, index=storage_pct.index, dtype=float)
        history_by_doy: dict[int, list[float]] = {}

        for date, value in storage_pct.items():
            doy = int(date.dayofyear)
            history = history_by_doy.setdefault(doy, [])
            if len(history) >= 2:
                seasonal_avg.loc[date] = float(np.mean(history))
                seasonal_std.loc[date] = max(float(np.std(history, ddof=1)), 0.01)
            if np.isfinite(value):
                history.append(float(value))

        shifted = storage_pct.shift(1)
        fallback_avg = shifted.rolling(365, min_periods=30).mean()
        fallback_std = shifted.rolling(365, min_periods=30).std().clip(lower=0.01)
        seasonal_avg = seasonal_avg.combine_first(fallback_avg)
        seasonal_std = seasonal_std.combine_first(fallback_std)
        deviation = (storage_pct - seasonal_avg) / seasonal_std
        return seasonal_avg, deviation

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        issues = []
        nan_pct = df.isnull().mean()
        for col, pct in nan_pct.items():
            if pct > 0.15:
                issues.append(f"{col}: {pct:.0%} missing")
        if issues:
            for i in issues:
                logger.warning(f"Data quality: {i}")
        else:
            logger.info("Data validation: PASSED")
        return df

    # ── Synthetic fallbacks (used only when APIs fail) ────────────────

    def _synthetic_storage(self, start, end):
        from data.synthetic import generate_all_data
        return generate_all_data(start, end)["storage"]

    def _synthetic_lng(self, start, end):
        from data.synthetic import generate_all_data
        data = generate_all_data(start, end)
        return data["lng"]

    def _synthetic_weather(self, start, end):
        from data.synthetic import generate_all_data
        data = generate_all_data(start, end)
        return data["weather"].add_prefix("wx_").rename(
            columns={"wx_wx_hdd_anomaly": "wx_hdd_anomaly",
                     "wx_wx_hdd": "wx_hdd"})

    def _synthetic_commodities(self, start, end):
        from data.synthetic import generate_all_data
        data = generate_all_data(start, end)
        df = data["ttf"][["price", "log_return"]].rename(
            columns={"price": "ttf_price", "log_return": "ttf_log_return"})
        df["carbon_price"] = data["carbon"]["price"]
        return df

    def _synthetic_power(self, start, end, commodities):
        from data.synthetic import generate_all_data
        data = generate_all_data(start, end)
        pwr  = data["power"]
        return pd.DataFrame({
            "price_DE":       pwr["price_DE"],
            "wind_actual":    (pwr["wind_actual"]  + pwr.get("solar_actual",0)) * 10,
            "solar_actual":   pwr.get("solar_actual", pd.Series(0, index=pwr.index)) * 5,
            "wind_forecast":  pwr["wind_forecast"] * 10,
            "solar_forecast": pwr.get("solar_forecast", pd.Series(0, index=pwr.index)) * 5,
            "renewable_actual": (pwr["wind_actual"] + pwr.get("solar_actual", 0)) * 15,
        })

    # ── Metadata ──────────────────────────────────────────────────────

    def _save_status(self, path):
        with open(path, "w") as f:
            json.dump({
                "updated_at": datetime.now().isoformat(),
                "data_status": self.data_status,
                "data_coverage": self.data_coverage,
                "allow_synthetic_fallback": self.allow_synthetic_fallback,
            }, f, indent=2)

    def _load_status(self, path):
        if path.exists():
            with open(path) as f:
                d = json.load(f)
                self.data_status = d.get("data_status", self.data_status)
                self.data_coverage = d.get("data_coverage", self.data_coverage)

    def _save_metadata(self, df):
        meta = {
            "updated_at":  datetime.now().isoformat(),
            "n_rows":      len(df),
            "n_cols":      len(df.columns),
            "date_start":  str(df.index.min().date()),
            "date_end":    str(df.index.max().date()),
            "data_status": self.data_status,
            "data_coverage": self.data_coverage,
            "allow_synthetic_fallback": self.allow_synthetic_fallback,
            "columns":     list(df.columns),
        }
        with open(self.cache / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start",   default=None)
    parser.add_argument("--end",     default=None)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--real-only",
        action="store_true",
        help="Fail instead of using synthetic demo fallback for unavailable sources.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update the cache through today's date. Intended for scheduled jobs.",
    )
    args = parser.parse_args()

    pipe = DataPipeline(allow_synthetic_fallback=False if args.real_only else None)
    end = args.end
    if args.update and end is None:
        end = datetime.utcnow().date().isoformat()

    df = pipe.run(start=args.start, end=end, force_refresh=args.refresh)

    print(f"\nDataset: {len(df):,} rows × {len(df.columns)} columns")
    print(f"Range:   {df.index.min().date()} → {df.index.max().date()}")
    print(f"\nData status:")
    for k, v in pipe.get_data_status().items():
        icon = "✓ REAL" if v == "real" else ("~ MIXED" if "fill" in v else "~ SYNTHETIC")
        print(f"  {k:16s}: {icon}")
