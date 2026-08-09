from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_market.config import ResearchConfig
from energy_market.evaluation import compare_forecasts, forecast_metrics, qlike_loss
from energy_market.forecasting import MODEL_SPECS, latest_coefficients, walk_forward_forecast


def test_walk_forward_forecast_is_positive_and_purged(
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    result = walk_forward_forecast(forecast_dataset, research_config)
    expected = len(forecast_dataset) - (
        research_config.min_train_sessions + research_config.purge_sessions
    )
    assert len(result) == expected
    assert (result.filter(like="forecast_") > 0).all().all()
    first_date = result.index[0]
    first_position = forecast_dataset.index.get_loc(first_date)
    expected_train_end = forecast_dataset.index[first_position - research_config.purge_sessions - 1]
    assert pd.Timestamp(result.iloc[0]["train_end_har"]) == expected_train_end
    assert result.iloc[0]["n_train_har"] == research_config.min_train_sessions


def test_latest_coefficients_cover_every_model(
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    coefficients = latest_coefficients(forecast_dataset, research_config)
    assert set(coefficients["model"]) == {spec.name for spec in MODEL_SPECS}
    for spec in MODEL_SPECS:
        assert set(coefficients.loc[coefficients["model"] == spec.name, "feature"]) == set(
            spec.features
        )


def test_forecast_rejects_missing_and_short_data(
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        walk_forward_forecast(forecast_dataset.drop(columns="log_rv_1"), research_config)
    with pytest.raises(ValueError, match="too short"):
        walk_forward_forecast(forecast_dataset.iloc[:100], research_config)


def test_qlike_contract() -> None:
    actual = np.array([1.0, 2.0])
    assert np.allclose(qlike_loss(actual, actual), 0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        qlike_loss([0.0], [1.0])


def test_metrics_and_comparison_are_deterministic(research_config: ResearchConfig) -> None:
    index = pd.bdate_range("2021-01-01", periods=520)
    actual = np.linspace(0.001, 0.02, len(index))
    forecasts = pd.DataFrame(
        {
            "actual_variance": actual,
            "forecast_har": actual * 1.25,
            "forecast_har_storage": actual * 1.05,
            "forecast_har_physical": actual * 1.10,
        },
        index=index,
    )
    metrics = forecast_metrics(forecasts, research_config)
    assert {"overall", "2021", "2022", "crisis", "excluding_crisis"}.issubset(metrics["period"])
    comparison = compare_forecasts(forecasts, research_config)
    overall = comparison.loc[
        (comparison["period"] == "overall") & (comparison["challenger"] == "har_storage")
    ].iloc[0]
    assert overall["qlike_improvement_pct"] > 0
    assert overall["significant_5pct"]
    repeated = compare_forecasts(forecasts, research_config)
    pd.testing.assert_frame_equal(comparison, repeated)
