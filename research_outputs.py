"""
Research Output Store
=====================
Builds and loads precomputed research artifacts for the dashboard.

The dashboard should be a fast visual layer, not a second analysis engine.
This module creates a reproducible snapshot under ``outputs/`` that Streamlit
can load directly.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")


def build_research_outputs(
    force_refresh: bool = False,
    allow_synthetic_fallback: bool | None = None,
    output_dir: Path | str = OUTPUT_DIR,
) -> dict[str, Any]:
    """
    Run the research pipeline once and save dashboard-ready artifacts.

    Returns the same in-memory bundle that the dashboard consumes.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from data.pipeline import DataPipeline
    from signals.signals import build_composite_signal
    from strategy.strategy import StrategyConfig, compute_performance, run_backtest
    from analysis.analysis import compute_spark_spread, run_all_analyses

    pipe = DataPipeline(allow_synthetic_fallback=allow_synthetic_fallback)
    master = pipe.run(force_refresh=force_refresh)
    signals = build_composite_signal(master)
    backtest = run_backtest(master, signals, StrategyConfig())
    perf = compute_performance(backtest)
    stats = run_all_analyses(master, signals)
    spark_spread = compute_spark_spread(master)

    bundle = {
        "master": master,
        "signals": signals,
        "backtest": backtest,
        "perf": perf,
        "stats": stats,
        "spark_spread": spark_spread,
        "status": pipe.get_data_status(),
        "coverage": pipe.get_data_coverage(),
        "allow_synthetic_fallback": pipe.allow_synthetic_fallback,
    }
    save_research_outputs(bundle, output_dir)
    return bundle


def save_research_outputs(bundle: dict[str, Any], output_dir: Path | str = OUTPUT_DIR) -> None:
    """Persist a research bundle to stable parquet/csv/json files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle["master"].to_parquet(output_dir / "master.parquet")
    bundle["signals"].to_parquet(output_dir / "signals.parquet")
    bundle["backtest"].to_parquet(output_dir / "backtest.parquet")
    bundle["spark_spread"].to_frame("clean_spark_spread").to_parquet(
        output_dir / "spark_spread.parquet"
    )

    perf = bundle.get("perf", {})
    _write_json(output_dir / "performance_overall.json", perf.get("overall", {}))
    _write_frame(perf.get("by_year"), output_dir / "performance_by_year.csv")
    _write_frame(perf.get("by_regime"), output_dir / "performance_by_regime.csv")

    stats = bundle.get("stats", {})
    _write_frame(stats.get("granger"), output_dir / "granger_tests.csv")
    _write_frame(stats.get("stationarity"), output_dir / "stationarity_tests.csv")
    _write_frame(stats.get("cross_country"), output_dir / "cross_country.csv")

    signal_diag = stats.get("signal_diagnostics", {})
    _write_frame(
        signal_diag.get("component_summary"),
        output_dir / "signal_component_diagnostics.csv",
    )
    _write_json(
        output_dir / "signal_diagnostics.json",
        signal_diag.get("metadata", {}),
    )

    regime = stats.get("regime", {})
    _write_frame(regime.get("signal_stats"), output_dir / "regime_signal_stats.csv")
    _write_frame(regime.get("granger_by_regime"), output_dir / "regime_granger.csv")
    _write_frame(regime.get("price_response"), output_dir / "regime_price_response.csv")

    _write_json(output_dir / "nonlinearity.json", stats.get("nonlinearity", {}))
    scarcity_risk = stats.get("scarcity_risk", {})
    risk_dataset = scarcity_risk.get("dataset")
    if isinstance(risk_dataset, pd.DataFrame) and not risk_dataset.empty:
        risk_dataset.to_parquet(output_dir / "scarcity_risk_dataset.parquet")
    else:
        pd.DataFrame().to_parquet(output_dir / "scarcity_risk_dataset.parquet")
    _write_frame(
        scarcity_risk.get("feature_results"),
        output_dir / "scarcity_risk_feature_tests.csv",
    )
    _write_frame(
        scarcity_risk.get("target_summary"),
        output_dir / "scarcity_risk_target_summary.csv",
    )
    _write_frame(
        scarcity_risk.get("robustness"),
        output_dir / "scarcity_risk_robustness.csv",
    )
    _write_json(
        output_dir / "scarcity_risk_metadata.json",
        scarcity_risk.get("metadata", {}),
    )
    spark_summary = stats.get("spark_spread", {}).copy()
    spark_summary.pop("series", None)
    _write_json(output_dir / "spark_spread_summary.json", spark_summary)

    master = bundle["master"]
    metadata = {
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "date_start": str(master.index.min().date()),
        "date_end": str(master.index.max().date()),
        "n_rows": int(len(master)),
        "n_cols": int(len(master.columns)),
        "data_status": bundle.get("status", {}),
        "data_coverage": bundle.get("coverage", {}),
        "allow_synthetic_fallback": bundle.get("allow_synthetic_fallback"),
        "methodology": {
            "storage_signal": "historical-only day-of-year z-score; precomputed deviations ignored",
            "weather_signal": "historical-only HDD z-score; precomputed weather anomalies ignored",
            "granger_significance": "Benjamini-Hochberg FDR-adjusted across signal/lag tests",
            "stationarity": "ADF and KPSS diagnostics saved for Granger input series",
            "forward_return_horizon": "pre-specified weekly horizon; not selected from Granger best lag",
            "signal_dominance": "component diagnostics report storage weight and composite-SDI correlation",
            "scarcity_risk": "next-week volatility and large-move targets use t+1 through t+7 only",
            "synthetic_data_policy": "strict runs can disable synthetic fallback; metadata reports source status",
        },
    }
    _write_json(output_dir / "metadata.json", metadata)


def load_research_outputs(
    output_dir: Path | str = OUTPUT_DIR,
    recompute_if_missing: bool = True,
) -> dict[str, Any]:
    """
    Load a saved research bundle.

    If outputs are missing, optionally rebuild them once. This keeps the app easy
    to use locally while ensuring normal dashboard startup is just file loading.
    """
    output_dir = Path(output_dir)
    required = [
        "master.parquet",
        "signals.parquet",
        "backtest.parquet",
        "spark_spread.parquet",
        "granger_tests.csv",
        "metadata.json",
    ]
    missing = [name for name in required if not (output_dir / name).exists()]
    if missing:
        if recompute_if_missing:
            return build_research_outputs(output_dir=output_dir)
        raise FileNotFoundError(
            f"Missing research outputs: {', '.join(missing)}. Run `make analysis` first."
        )

    metadata = _read_json(output_dir / "metadata.json")
    performance = {
        "overall": _read_json(output_dir / "performance_overall.json"),
        "by_year": _read_frame(output_dir / "performance_by_year.csv"),
        "by_regime": _read_frame(output_dir / "performance_by_regime.csv"),
    }
    stats = {
        "granger": _read_frame(output_dir / "granger_tests.csv"),
        "stationarity": _read_frame(output_dir / "stationarity_tests.csv"),
        "signal_diagnostics": {
            "component_summary": _read_frame(output_dir / "signal_component_diagnostics.csv"),
            "metadata": _read_json(output_dir / "signal_diagnostics.json"),
        },
        "cross_country": _read_frame(output_dir / "cross_country.csv"),
        "regime": {
            "signal_stats": _read_frame(output_dir / "regime_signal_stats.csv"),
            "granger_by_regime": _read_frame(output_dir / "regime_granger.csv"),
            "price_response": _read_frame(output_dir / "regime_price_response.csv"),
        },
        "nonlinearity": _read_json(output_dir / "nonlinearity.json"),
        "scarcity_risk": {
            "dataset": _read_parquet(output_dir / "scarcity_risk_dataset.parquet"),
            "feature_results": _read_frame(output_dir / "scarcity_risk_feature_tests.csv"),
            "target_summary": _read_frame(output_dir / "scarcity_risk_target_summary.csv"),
            "robustness": _read_frame(output_dir / "scarcity_risk_robustness.csv"),
            "metadata": _read_json(output_dir / "scarcity_risk_metadata.json"),
        },
        "spark_spread": _read_json(output_dir / "spark_spread_summary.json"),
    }

    spark_df = pd.read_parquet(output_dir / "spark_spread.parquet")
    return {
        "master": pd.read_parquet(output_dir / "master.parquet"),
        "signals": pd.read_parquet(output_dir / "signals.parquet"),
        "backtest": pd.read_parquet(output_dir / "backtest.parquet"),
        "perf": performance,
        "stats": stats,
        "spark_spread": spark_df["clean_spark_spread"],
        "status": metadata.get("data_status", {}),
        "coverage": metadata.get("data_coverage", {}),
        "allow_synthetic_fallback": metadata.get("allow_synthetic_fallback"),
        "output_metadata": metadata,
    }


def _write_frame(df: pd.DataFrame | None, path: Path) -> None:
    if df is None or df.empty:
        pd.DataFrame().to_csv(path, index=False)
    else:
        df.to_csv(path, index=False)


def _read_frame(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_parquet(path)


def _write_json(path: Path, obj: Any) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    return str(obj)
