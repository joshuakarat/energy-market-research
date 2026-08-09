from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from energy_market.config import ResearchConfig
from energy_market.data import (
    DataValidationError,
    audit_snapshot,
    build_market_sessions,
    load_snapshot,
    load_source_catalog,
)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"horizon_sessions": 0}, "positive"),
        ({"horizon_sessions": 6, "purge_sessions": 5}, "complete forecast horizon"),
        ({"min_train_sessions": 100}, "market year"),
        ({"refit_every_sessions": 0}, "positive"),
        ({"ridge_alphas": (0.0,)}, "positive values"),
        ({"bootstrap_samples": 99}, "at least 100"),
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ResearchConfig(**kwargs)


def test_config_is_serialisable() -> None:
    payload = ResearchConfig().to_dict()
    assert payload["horizon_sessions"] == 5
    assert payload["ridge_alphas"] == (0.01, 0.1, 1.0, 10.0, 100.0)


def test_load_snapshot_and_audit(tmp_path, synthetic_snapshot: pd.DataFrame) -> None:
    path = tmp_path / "snapshot.parquet"
    synthetic_snapshot.to_parquet(path)
    loaded = load_snapshot(path)
    audit = audit_snapshot(loaded)
    sessions = build_market_sessions(loaded)
    assert len(sessions) == int(synthetic_snapshot["ttf_observed"].sum())
    assert sessions.index.dayofweek.max() == 4
    assert audit.stored_return_mismatches > 0
    assert audit.nonpositive_ttf_prices == 0
    assert audit.to_dict()["calendar_rows"] == len(loaded)
    exact = np.log(sessions["ttf_price"]).diff()
    pd.testing.assert_series_equal(sessions["ttf_log_return"], exact, check_names=False)


def test_load_snapshot_errors(tmp_path, synthetic_snapshot: pd.DataFrame) -> None:
    with pytest.raises(FileNotFoundError):
        load_snapshot(tmp_path / "missing.parquet")
    missing = synthetic_snapshot.drop(columns="storage_pct")
    missing_path = tmp_path / "missing-column.parquet"
    missing.to_parquet(missing_path)
    with pytest.raises(DataValidationError, match="required columns"):
        load_snapshot(missing_path)
    duplicated = pd.concat([synthetic_snapshot.iloc[:2], synthetic_snapshot.iloc[[1]]])
    duplicate_path = tmp_path / "duplicate.parquet"
    duplicated.to_parquet(duplicate_path)
    with pytest.raises(DataValidationError, match="duplicate dates"):
        load_snapshot(duplicate_path)


def test_market_session_contract_errors(synthetic_snapshot: pd.DataFrame) -> None:
    no_sessions = synthetic_snapshot.copy()
    no_sessions["ttf_observed"] = False
    with pytest.raises(DataValidationError, match="no observed"):
        build_market_sessions(no_sessions)
    nonpositive = synthetic_snapshot.copy()
    first_session = nonpositive.index[nonpositive["ttf_observed"]][0]
    nonpositive.loc[first_session, "ttf_price"] = 0.0
    with pytest.raises(DataValidationError, match="strictly positive"):
        build_market_sessions(nonpositive)


def test_source_catalog_schema(tmp_path) -> None:
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({"schema_version": 1, "sources": []}), encoding="utf-8")
    assert load_source_catalog(valid)["sources"] == []
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
    with pytest.raises(DataValidationError, match="unsupported"):
        load_source_catalog(invalid)
