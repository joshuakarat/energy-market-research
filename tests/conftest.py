from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_market.config import ResearchConfig
from energy_market.features import build_forecast_dataset


@pytest.fixture(scope="session")
def research_config() -> ResearchConfig:
    return ResearchConfig(
        min_train_sessions=252,
        refit_every_sessions=63,
        seasonal_years=3,
        seasonal_min_observations=10,
        inner_cv_splits=2,
        ridge_alphas=(0.1, 1.0),
        bootstrap_samples=100,
        bootstrap_block_length=5,
        random_seed=17,
    )


@pytest.fixture(scope="session")
def synthetic_snapshot() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2018-01-01", periods=1_500, freq="D")
    seasonal = np.sin(2.0 * np.pi * dates.dayofyear / 365.25)
    storage = 0.58 + 0.28 * seasonal + rng.normal(0, 0.01, len(dates))
    lng = 900.0 + 80.0 * np.cos(2.0 * np.pi * dates.dayofyear / 365.25)
    lng += rng.normal(0, 25, len(dates))
    hdd = np.maximum(0.0, 8.0 - 8.0 * seasonal + rng.normal(0, 1.0, len(dates)))
    observed = dates.dayofweek < 5
    observed_dates = dates[observed]
    session_returns = rng.normal(0.0002, 0.025, len(observed_dates))
    session_price = 25.0 * np.exp(np.cumsum(session_returns))
    price = pd.Series(session_price, index=observed_dates).reindex(dates).ffill(limit=3)
    frame = pd.DataFrame(
        {
            "storage_pct": storage,
            "lng_sendout": lng,
            "wx_hdd": hdd,
            "ttf_price": price,
            "ttf_observed": observed,
            "ttf_log_return": 0.0,
        },
        index=dates,
    )
    return frame


@pytest.fixture(scope="session")
def forecast_dataset(
    synthetic_snapshot: pd.DataFrame,
    research_config: ResearchConfig,
) -> pd.DataFrame:
    return build_forecast_dataset(synthetic_snapshot, research_config)
