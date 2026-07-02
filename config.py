"""
European Energy Signal System — Configuration
==============================================
Central configuration for all parameters, API keys, and constants.

API keys are read from environment variables or a local ``.env`` file:

    export GIE_API_KEY="your_key"
    export ENTSOE_API_KEY="your_key"

Never commit real API keys to GitHub. Use ``.env`` locally and GitHub Secrets
for automated workflows.
"""

import os
from typing import List, Dict

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # python-dotenv is listed in requirements, but this keeps imports robust.
    pass

# ─── API KEYS ─────────────────────────────────────────────────────────────────
# Keep defaults in safe demo mode. Real keys belong in .env or GitHub Secrets.
GIE_API_KEY    = os.getenv("GIE_API_KEY", "DEMO")
ENTSOE_API_KEY = os.getenv("ENTSOE_API_KEY", "DEMO")

# Synthetic fallback is useful for tests and public demos, but serious research
# runs should disable it so missing credentials or failed APIs are obvious.
ALLOW_SYNTHETIC_FALLBACK = os.getenv(
    "ALLOW_SYNTHETIC_FALLBACK", "true"
).strip().lower() in {"1", "true", "yes", "y"}

# ─── DATE RANGE ───────────────────────────────────────────────────────────────
DATA_START = "2018-01-01"
DATA_END   = "2024-12-31"

# ─── GIE COUNTRIES ────────────────────────────────────────────────────────────
GIE_COUNTRIES: List[str] = ["DE", "FR", "NL", "AT", "IT", "ES", "BE"]

ENTSOE_AREAS: Dict[str, str] = {
    "DE": "DE_LU",
    "FR": "FR",
    "NL": "NL",
    "BE": "BE",
    "IT": "IT_NORD",
}

WEATHER_CITIES: Dict[str, Dict] = {
    "Berlin":    {"lat": 52.52, "lon": 13.40, "weight": 0.40},
    "Paris":     {"lat": 48.85, "lon":  2.35, "weight": 0.30},
    "Amsterdam": {"lat": 52.37, "lon":  4.90, "weight": 0.30},
}

# ─── SMARD (German power market — free, no key) ───────────────────────────────
SMARD_BASE_URL = "https://www.smard.de/app/chart_data"
SMARD_FILTERS = {
    "day_ahead_price": 4169,   # DE day-ahead power price
    "wind_onshore":    1223,   # Wind onshore actual generation
    "wind_offshore":   1225,   # Wind offshore actual generation
    "solar":           4067,   # Solar PV actual generation
    "load":            5000,   # Total load
}

# ─── SIGNAL PARAMETERS ────────────────────────────────────────────────────────
STORAGE_SEASONAL_WINDOW_YEARS = 5
STORAGE_SCARCITY_THRESHOLD    = -1.0
STORAGE_SURPLUS_THRESHOLD     =  1.0
LNG_ROLLING_WINDOW_DAYS       = 30
HDD_BASE_TEMP                 = 15.5

SIGNAL_WEIGHTS: Dict[str, float] = {
    "storage_deviation":  0.85,
    "lng_surprise":       0.05,
    "heating_anomaly":    0.05,
    "renewable_surprise": 0.05,
}

# ─── STRATEGY PARAMETERS ──────────────────────────────────────────────────────
SIGNAL_ENTRY_THRESHOLD = 1.50
SIGNAL_HOLDING_PERIOD  = 7
MAX_POSITION_RISK      = 0.02
TRANSACTION_COST_PCT   = 0.001
BACKTEST_TRAIN_YEARS   = 2

# ─── RESEARCH HORIZONS / GRANGER TESTS ────────────────────────────────────────
# Pre-specified before looking at Granger results. This avoids using an
# in-sample "best lag" to define the forward-return tests.
FORWARD_RETURN_HORIZON = SIGNAL_HOLDING_PERIOD
GRANGER_MAX_LAG = 10
GRANGER_ALPHA   = 0.05

# ─── REGIME THRESHOLDS ────────────────────────────────────────────────────────
REGIMES: Dict[str, str] = {
    "scarcity":   "Storage Deficit  (< -1σ)",
    "normal":     "Normal Market    (-1σ to +1σ)",
    "oversupply": "Storage Surplus  (> +1σ)",
}

# ─── KEY EVENTS FOR ANNOTATION ────────────────────────────────────────────────
EVENTS = {
    "2021-10-01": "Supply Crunch Begins",
    "2022-02-24": "Russia Invades Ukraine",
    "2022-06-16": "Nord Stream 1 to 40%",
    "2022-09-05": "Nord Stream 1 Halted",
    "2023-01-01": "Post-Crisis Normalisation",
}

# ─── SPARK SPREAD PARAMETERS ──────────────────────────────────────────────────
SPARK_HEAT_RATE      = 2.0    # MWh_gas / MWh_elec (≈50% CCGT efficiency)
SPARK_EMISSION_FACTOR = 0.202  # tCO2 / MWh_gas

# ─── PATHS ────────────────────────────────────────────────────────────────────
CACHE_DIR = "data/cache"
