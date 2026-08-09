from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_market.backtest import (
    BacktestResult,
    run_storage_strategy,
    strategy_performance_by_year,
    strategy_sensitivity,
)
from energy_market.cli import run_research
from energy_market.config import ResearchConfig
from energy_market.data import SnapshotAudit
from energy_market.evaluation import compare_forecasts, forecast_metrics
from energy_market.forecasting import latest_coefficients, walk_forward_forecast
from energy_market.reporting import (
    build_headline,
    file_sha256,
    source_tree_sha256,
    write_artifacts,
    write_json,
)


def test_strategy_has_session_valid_trade_ledger(
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    result = run_storage_strategy(forecast_dataset, research_config)
    assert not result.trades.empty
    assert result.metrics["n_trades"] == len(result.trades)
    assert (result.trades["holding_sessions"] == research_config.horizon_sessions).all()
    assert (result.trades["round_trip_cost"] > 0).all()
    assert result.daily.index.dayofweek.max() == 4
    ordered = result.trades.sort_values("entry_date")
    assert (
        pd.to_datetime(ordered["entry_date"].iloc[1:]).to_numpy()
        > pd.to_datetime(ordered["exit_date"].iloc[:-1]).to_numpy()
    ).all()
    assert np.isfinite(result.metrics["sharpe_ci_low_95"])
    assert result.metrics["turnover"] > 0


def test_strategy_empty_and_invalid_paths(
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    flat = forecast_dataset.copy()
    flat["storage_scarcity_z"] = 0.0
    result = run_storage_strategy(flat, research_config)
    assert result.metrics == {"n_trades": 0}
    with pytest.raises(ValueError, match="missing columns"):
        run_storage_strategy(flat.drop(columns="ttf_price"), research_config)
    with pytest.raises(ValueError, match="positive"):
        run_storage_strategy(flat, research_config, threshold_z=0)
    with pytest.raises(ValueError, match="negative"):
        run_storage_strategy(flat, research_config, side_cost_bps=-1)


def test_strategy_robustness_tables(
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    result = run_storage_strategy(forecast_dataset, research_config, compute_uncertainty=False)
    by_year = strategy_performance_by_year(result, research_config)
    sensitivity = strategy_sensitivity(forecast_dataset, research_config)
    assert by_year["sessions"].sum() == len(result.daily)
    assert len(sensitivity) == 24
    assert set(sensitivity["holding_sessions"]) == {3, 5, 10}
    empty = BacktestResult(pd.DataFrame(), pd.DataFrame(), {"n_trades": 0})
    assert strategy_performance_by_year(empty, research_config).empty


def _audit(snapshot: pd.DataFrame) -> SnapshotAudit:
    observed = snapshot.loc[snapshot["ttf_observed"]]
    return SnapshotAudit(
        calendar_rows=len(snapshot),
        first_date=str(snapshot.index.min().date()),
        last_date=str(snapshot.index.max().date()),
        market_sessions=len(observed),
        first_market_session=str(observed.index.min().date()),
        last_market_session=str(observed.index.max().date()),
        duplicate_dates=0,
        nonpositive_ttf_prices=0,
        stored_return_mismatches=1,
        excluded_contaminated_columns=(),
        missing_fraction={},
    )


def test_reporting_writes_hashed_evidence_bundle(
    tmp_path: Path,
    synthetic_snapshot: pd.DataFrame,
    forecast_dataset: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    input_path = root / "snapshot.parquet"
    synthetic_snapshot.to_parquet(input_path)
    output = root / "outputs"
    forecasts = walk_forward_forecast(forecast_dataset, research_config)
    metrics = forecast_metrics(forecasts, research_config)
    comparisons = compare_forecasts(forecasts, research_config)
    coefficients = latest_coefficients(forecast_dataset, research_config)
    backtest = run_storage_strategy(forecast_dataset, research_config)
    by_year = strategy_performance_by_year(backtest, research_config)
    sensitivity = strategy_sensitivity(forecast_dataset, research_config)
    manifest = write_artifacts(
        project_root=root,
        input_path=input_path,
        output_dir=output,
        config=research_config,
        audit=_audit(synthetic_snapshot),
        dataset=forecast_dataset,
        forecasts=forecasts,
        metrics=metrics,
        comparisons=comparisons,
        coefficients=coefficients,
        backtest=backtest,
        strategy_by_year=by_year,
        sensitivity=sensitivity,
        catalog={"schema_version": 1, "sources": []},
    )
    assert manifest["input"]["sha256"] == file_sha256(input_path)
    assert (output / "run_manifest.json").exists()
    assert (
        (output / "research_note.md")
        .read_text(encoding="utf-8")
        .startswith("# Generated Research Note")
    )
    headline = build_headline(_audit(synthetic_snapshot), metrics, comparisons, backtest)
    assert headline["oos_forecasts"] == len(forecasts)


def test_write_json_handles_numpy_and_timestamp(tmp_path: Path) -> None:
    path = tmp_path / "payload.json"
    write_json(path, {"number": np.int64(3), "date": pd.Timestamp("2020-01-01")})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {"date": "2020-01-01T00:00:00", "number": 3}


def test_source_tree_hash_ignores_outputs(tmp_path: Path) -> None:
    (tmp_path / "source.py").write_text("value = 1\n", encoding="utf-8")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "generated.json").write_text("one", encoding="utf-8")
    first = source_tree_sha256(tmp_path)
    (outputs / "generated.json").write_text("two", encoding="utf-8")
    assert source_tree_sha256(tmp_path) == first
    (tmp_path / "source.py").write_text("value = 2\n", encoding="utf-8")
    assert source_tree_sha256(tmp_path) != first


def test_full_research_runner(
    tmp_path: Path,
    synthetic_snapshot: pd.DataFrame,
    research_config: ResearchConfig,
) -> None:
    input_path = tmp_path / "snapshot.parquet"
    synthetic_snapshot.to_parquet(input_path)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"schema_version": 1, "sources": []}), encoding="utf-8")
    result = run_research(
        input_path=input_path,
        output_dir=tmp_path / "outputs",
        catalog_path=catalog,
        config=research_config,
    )
    assert result["headline"]["oos_forecasts"] > 0
    assert (tmp_path / "outputs" / "headline.json").exists()
