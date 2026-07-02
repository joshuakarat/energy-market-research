"""
GIE AGSI+ / ALSI Data Source
==============================
Client for European gas storage (AGSI+) and LNG send-out (ALSI).

  - EU aggregate requires param: type=EU  (NOT country=EU)
  - Date field is: gasDayStart  (NOT gasDayStartedOn)
  - Fill percentage field: full  (0–100 scale, divide by 100)
  - size parameter controls records per page; API paginates via last_page
"""

import requests
import pandas as pd
import numpy as np
import time
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)

AGSI_BASE = "https://agsi.gie.eu/api"
ALSI_BASE = "https://alsi.gie.eu/api"

# Observed GIE API conventions:
#   type=EU    -> EU aggregate (gasDayStart, full, workingGasVolume, ...)
#   country=DE -> Germany only with the same broad field structure


class GIEClient:

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {"x-key": api_key}
        self.is_demo = api_key in ("DEMO", "", None)
        if not self.is_demo:
            logger.info("GIE: Live API key configured")

    # ── AGSI: European Gas Storage ────────────────────────────────────

    def fetch_storage_aggregate(self, start: str, end: str) -> pd.DataFrame:
        """
        Fetch EU aggregate gas storage using confirmed-working param: type=EU.
        Falls back to per-country aggregation if type=EU returns nothing.
        """
        if self.is_demo:
            return self._synthetic_storage(start, end)

        all_rows = []
        current  = datetime.strptime(start, "%Y-%m-%d")
        end_dt   = datetime.strptime(end,   "%Y-%m-%d")

        while current <= end_dt:
            chunk_end = min(current + timedelta(days=89), end_dt)
            rows = self._fetch_eu_aggregate(current, chunk_end)
            if rows:
                all_rows.extend(rows)
                logger.info(f"GIE AGSI+ EU: {current.date()}→{chunk_end.date()}: "
                            f"{len(rows)} rows")
            else:
                # Fallback: aggregate individual countries
                rows = self._fetch_by_countries(current, chunk_end)
                all_rows.extend(rows)
                logger.info(f"GIE AGSI+ countries: {current.date()}→{chunk_end.date()}: "
                            f"{len(rows)} rows")
            current = chunk_end + timedelta(days=1)
            time.sleep(0.3)

        if not all_rows:
            logger.warning("GIE AGSI+: no data — using synthetic fallback")
            return self._synthetic_storage(start, end)

        df = self._build_storage_df(pd.DataFrame(all_rows))
        return df

    def _fetch_eu_aggregate(self, start: datetime, end: datetime) -> List[Dict]:
        """
        Fetch EU aggregate with type=EU (confirmed working from debug output).
        Handles pagination via last_page field.
        """
        all_rows = []
        page     = 1
        while True:
            try:
                params = {
                    "type":  "EU",
                    "from":  start.strftime("%Y-%m-%d"),
                    "to":    end.strftime("%Y-%m-%d"),
                    "size":  200,
                    "page":  page,
                }
                r = requests.get(AGSI_BASE, headers=self.headers,
                                 params=params, timeout=30)
                r.raise_for_status()
                resp = r.json()

                data = resp.get("data", [])
                if data:
                    all_rows.extend(data)

                last_page = resp.get("last_page", 1)
                if page >= last_page or not data:
                    break
                page += 1
                time.sleep(0.2)
            except Exception as e:
                logger.debug(f"GIE EU aggregate page {page} failed: {e}")
                break
        return all_rows

    def _fetch_by_countries(self, start: datetime,
                             end: datetime) -> List[Dict]:
        """
        Fetch major countries individually and average to EU aggregate.
        Used as fallback when type=EU returns nothing.
        """
        countries = ["DE", "FR", "IT", "NL", "AT", "ES", "BE", "PL", "CZ"]
        by_date: Dict[str, Dict] = {}

        for country in countries:
            page = 1
            while True:
                try:
                    params = {
                        "country": country,
                        "from":    start.strftime("%Y-%m-%d"),
                        "to":      end.strftime("%Y-%m-%d"),
                        "size":    200,
                        "page":    page,
                    }
                    r = requests.get(AGSI_BASE, headers=self.headers,
                                     params=params, timeout=30)
                    r.raise_for_status()
                    resp = r.json()
                    rows = resp.get("data", [])

                    for row in rows:
                        # gasDayStart confirmed as the correct date field
                        date = (row.get("gasDayStart") or
                                row.get("gasDayEnd") or
                                row.get("gasDayStartedOn") or "")
                        if not date:
                            continue
                        date = str(date)[:10]

                        if date not in by_date:
                            by_date[date] = {
                                "gasDayStart":  date,
                                "full_pct_sum": 0.0,
                                "gas_sum":      0.0,
                                "wgv_sum":      0.0,
                                "n":            0,
                            }
                        entry = by_date[date]
                        try:
                            full = float(row.get("full", 0) or 0)
                            gas  = float(row.get("gasInStorage", 0) or 0)
                            wgv  = float(row.get("workingGasVolume", 0) or 0)
                            entry["full_pct_sum"] += full
                            entry["gas_sum"]      += gas
                            entry["wgv_sum"]      += wgv
                            entry["n"]            += 1
                        except (ValueError, TypeError):
                            pass

                    last_page = resp.get("last_page", 1)
                    if page >= last_page or not rows:
                        break
                    page += 1
                    time.sleep(0.15)
                except Exception as e:
                    logger.debug(f"GIE {country} failed: {e}")
                    break

        # Build EU aggregate rows
        result = []
        for date, entry in sorted(by_date.items()):
            n = entry["n"]
            if n == 0:
                continue
            result.append({
                "gasDayStart":    date,
                "full":           entry["full_pct_sum"] / n,      # Already 0-100
                "gasInStorage":   entry["gas_sum"],
                "workingGasVolume": entry["wgv_sum"],
            })

        logger.info(f"GIE: country aggregation → {len(result)} EU dates")
        return result

    def _build_storage_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert raw rows to clean storage DataFrame."""
        # Date: gasDayStart confirmed from debug output
        date_col = None
        for c in ["gasDayStart", "gasDayEnd", "gasDayStartedOn", "gasDay", "date"]:
            if c in df.columns:
                date_col = c
                break
        if date_col is None:
            logger.error(f"GIE: no date column found. Columns: {list(df.columns)}")
            return pd.DataFrame()

        df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
        df = (df.dropna(subset=["_date"])
                .sort_values("_date")
                .drop_duplicates("_date")
                .set_index("_date"))
        df.index.name = "date"

        # storage_pct from 'full' field (confirmed 0-100 scale)
        if "full" in df.columns:
            df["storage_pct"] = pd.to_numeric(df["full"], errors="coerce") / 100.0
        else:
            logger.error("GIE: 'full' column not found")
            return pd.DataFrame()

        df["storage_pct"] = df["storage_pct"].clip(0, 1)

        logger.info(f"GIE AGSI+: {len(df)} daily obs "
                    f"({df.index.min().date()} → {df.index.max().date()}) ✓ REAL DATA")
        return df[["storage_pct"]].copy()

    # ── ALSI: LNG Terminals ────────────────────────────────────────────

    def fetch_lng_sendout(self, start: str, end: str) -> pd.DataFrame:
        if self.is_demo:
            return self._synthetic_lng(start, end)

        all_rows = []
        current  = datetime.strptime(start, "%Y-%m-%d")
        end_dt   = datetime.strptime(end,   "%Y-%m-%d")

        while current <= end_dt:
            chunk_end = min(current + timedelta(days=89), end_dt)
            # Try type=EU (same pattern as AGSI)
            rows = self._fetch_lng_chunk(current, chunk_end, param_type="type")
            if not rows:
                rows = self._fetch_lng_chunk(current, chunk_end, param_type="country")
            all_rows.extend(rows)
            logger.debug(f"GIE ALSI: {current.date()}→{chunk_end.date()}: {len(rows)} rows")
            current = chunk_end + timedelta(days=1)
            time.sleep(0.3)

        if not all_rows:
            logger.warning("GIE ALSI: no data — using synthetic fallback")
            return self._synthetic_lng(start, end)

        df = self._build_lng_df(pd.DataFrame(all_rows))
        return df

    def _fetch_lng_chunk(self, start: datetime, end: datetime,
                          param_type: str = "type") -> List[Dict]:
        all_rows = []
        page     = 1
        param_key = "type" if param_type == "type" else "country"
        while True:
            try:
                params = {
                    param_key: "EU",
                    "from":    start.strftime("%Y-%m-%d"),
                    "to":      end.strftime("%Y-%m-%d"),
                    "size":    200,
                    "page":    page,
                }
                r = requests.get(ALSI_BASE, headers=self.headers,
                                 params=params, timeout=30)
                r.raise_for_status()
                resp = r.json()
                rows = resp.get("data", [])
                all_rows.extend(rows)
                last_page = resp.get("last_page", 1)
                if page >= last_page or not rows:
                    break
                page += 1
                time.sleep(0.15)
            except Exception as e:
                logger.debug(f"GIE ALSI chunk failed: {e}")
                break
        return all_rows

    def _build_lng_df(self, df: pd.DataFrame) -> pd.DataFrame:
        date_col = None
        for c in ["gasDayStart","gasDayEnd","gasDayStartedOn","gasDay","date"]:
            if c in df.columns:
                date_col = c
                break
        if date_col is None:
            return pd.DataFrame()

        df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
        df = (df.dropna(subset=["_date"])
                .sort_values("_date")
                .drop_duplicates("_date")
                .set_index("_date"))
        df.index.name = "date"

        # Find sendout column (ALSI field names vary)
        for cand in ["sendOut","dtrs","send_out","sendout","dtrsendout","lngSendout"]:
            if cand in df.columns:
                df["sendout"] = pd.to_numeric(df[cand], errors="coerce")
                break

        if "sendout" not in df.columns:
            # Try first numeric column
            for col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce")
                if vals.notna().mean() > 0.5:
                    df["sendout"] = vals
                    logger.info(f"GIE ALSI: using column '{col}' as sendout")
                    break

        if "sendout" not in df.columns:
            logger.warning(f"GIE ALSI: no sendout column found. "
                           f"Columns: {list(df.columns)}")
            return pd.DataFrame()

        df["rolling_avg"] = df["sendout"].rolling(30, min_periods=5).mean()
        df["surprise"]    = ((df["sendout"] - df["rolling_avg"]) /
                             (df["rolling_avg"].clip(lower=1) + 1e-9))
        logger.info(f"GIE ALSI: {len(df)} daily obs ✓ REAL DATA")
        return df[["sendout","rolling_avg","surprise"]].dropna(subset=["sendout"])

    # ── Synthetic fallbacks ────────────────────────────────────────────

    def _synthetic_storage(self, start, end):
        from data.synthetic import generate_all_data
        return generate_all_data(start, end)["storage"]

    def _synthetic_lng(self, start, end):
        from data.synthetic import generate_all_data
        return generate_all_data(start, end)["lng"]
