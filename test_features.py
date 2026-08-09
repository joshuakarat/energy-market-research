from __future__ import annotations

import numpy as np
import pandas as pd

from energy_market.config import ResearchConfig
from energy_market.data import build_market_sessions
from energy_market.features import (
    HAR_FEATURES,
    PHYSICAL_FEATURES,
    build_forecast_dataset,
    build_physical_features,
    causal_rolling_zscore,
    causal_seasonal_zscore,
)


def test_causal_seasonal_score_is_future_invariant() -> None:
    index = pd.date_range("2018-01-01", "2021-12-31", freq="D")
    values = pd.Series(np.sin(2 * np.pi * index.dayofyear / 365.25), index=index)
    baseline = causal_seasonal_zscore(values, min_observations=10)
    changed = values.copy()
    changed.loc["2021-01-01":] += 100.0
    revised = causal_seasonal_zscore(changed, min_observations=10)
    pd.testing.assert_series_equal(baseline.loc[:"2020-12-31"], revised.loc[:"2020-12-31"])
    assert baseline.loc["2018"].isna().all()
    assert baseline.loc["2019"].notna().any()


def test_causal_rolling_score_excludes_current_value() -> None:
    index = pd.date_range("2020-01-01", periods=8)
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0], index=index)
    score = causal_rolling_zscore(values, window=5, min_observations=5)
    expected = (100.0 - np.mean([3, 4, 5, 6, 7])) / np.std([3, 4, 5, 6, 7], ddof=1)
    assert np.isclose(score.iloc[-1], expected)


def test_physical_features_apply_availability_lag(
    synthetic_snapshot: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    features = build_physical_features(synthetic_snapshot, research_config)
    assert features.index[0] == synthetic_snapshot.index[0] + pd.Timedelta(days=2)
    assert features["observation_date"].iloc[0] == synthetic_snapshot.index[0]
    assert set(PHYSICAL_FEATURES).issubset(features.columns)
    assert not any("renewable" in column for column in features.columns)


def test_forecast_dataset_uses_sessions_and_future_target(
    synthetic_snapshot: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    data = build_forecast_dataset(synthetic_snapshot, research_config)
    sessions = build_market_sessions(synthetic_snapshot)
    assert data.index.dayofweek.max() == 4
    assert set(HAR_FEATURES + PHYSICAL_FEATURES).issubset(data.columns)
    date = data.index[20]
    session_position = sessions.index.get_loc(date)
    forward = (
        sessions["ttf_log_return"]
        .pow(2)
        .iloc[session_position + 1 : session_position + 1 + research_config.horizon_sessions]
    )
    assert np.isclose(data.loc[date, "target_variance"], forward.sum())
    assert data.loc[date, "target_end_date"] == forward.index[-1]
    assert data.loc[date, "observation_date"] <= date - pd.Timedelta(days=2)
    assert set(data["regime"].dropna().unique()).issubset({"surplus", "normal", "scarcity"})
