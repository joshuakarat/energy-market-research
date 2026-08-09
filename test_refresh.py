from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_market import refresh
from energy_market.refresh import assemble_snapshot, refresh_snapshot


def _frames(start: str = "2020-01-01", periods: int = 160):
    dates = pd.date_range(start, periods=periods, freq="D")
    sessions = dates[dates.dayofweek < 5]
    storage = pd.DataFrame({"storage_pct": 0.5}, index=dates)
    lng = pd.DataFrame({"lng_sendout": 900.0}, index=dates)
    weather = pd.DataFrame({"wx_hdd": 8.0}, index=dates)
    market = pd.DataFrame(
        {
            "ttf_front_month_proxy": np.linspace(20, 30, len(sessions)),
            "eua_etc_proxy": np.linspace(25, 35, len(sessions)),
        },
        index=sessions,
    )
    smard = pd.DataFrame({"renewables_actual_mwh": 100.0}, index=dates)
    entsoe = pd.DataFrame({"power_price_DE_eur_mwh": 50.0}, index=dates)
    return dates, storage, lng, weather, market, smard, entsoe


def test_assemble_snapshot_preserves_market_missingness() -> None:
    dates, storage, lng, weather, market, smard, entsoe = _frames()
    result = assemble_snapshot(
        start=str(dates.min().date()),
        end=str(dates.max().date()),
        storage=storage,
        lng=lng,
        weather=weather,
        market=market,
        smard=smard,
        entsoe_prices=entsoe,
    )
    assert result["ttf_observed"].sum() == len(market)
    assert result.loc[result.index.dayofweek >= 5, "ttf_price"].isna().all()
    assert result["carbon_observed"].sum() == len(market)


def test_assemble_snapshot_fails_closed() -> None:
    dates, storage, lng, weather, market, smard, entsoe = _frames()
    kwargs = {
        "start": str(dates.min().date()),
        "end": str(dates.max().date()),
        "storage": storage,
        "lng": lng,
        "weather": weather,
        "market": market,
        "smard": smard,
        "entsoe_prices": entsoe,
    }
    with pytest.raises(ValueError, match="duplicate refreshed"):
        assemble_snapshot(**{**kwargs, "smard": pd.DataFrame({"wx_hdd": 1}, index=dates)})
    with pytest.raises(ValueError, match="missing core"):
        assemble_snapshot(**{**kwargs, "lng": pd.DataFrame(index=dates)})
    sparse_storage = storage.copy()
    sparse_storage.iloc[:40] = np.nan
    with pytest.raises(ValueError, match="storage coverage"):
        assemble_snapshot(**{**kwargs, "storage": sparse_storage})
    sparse_weather = weather.copy()
    sparse_weather.iloc[:40] = np.nan
    with pytest.raises(ValueError, match="weather coverage"):
        assemble_snapshot(**{**kwargs, "weather": sparse_weather})
    with pytest.raises(ValueError, match="fewer than 100"):
        assemble_snapshot(**{**kwargs, "market": market.iloc[:20]})


def test_refresh_writes_snapshot_and_sidecar(monkeypatch, tmp_path: Path) -> None:
    dates, storage, lng, weather, market, smard, entsoe = _frames()

    class Gie:
        def __init__(self, key):
            assert key == "gie"

        def fetch_storage(self, start, end):
            return storage

        def fetch_lng_sendout(self, start, end):
            return lng

    class Weather:
        def fetch(self, start, end):
            return weather

    class Smard:
        def fetch_power_snapshot(self, start, end):
            return smard

    class Entsoe:
        def __init__(self, key):
            assert key == "entsoe"

        def fetch_day_ahead_prices(self, country, start, end):
            series = entsoe.iloc[:, 0].copy()
            series.name = f"power_price_{country}_eur_mwh"
            return series

    monkeypatch.setattr(refresh, "GieClient", Gie)
    monkeypatch.setattr(refresh, "OpenMeteoClient", Weather)
    monkeypatch.setattr(refresh, "SmardClient", Smard)
    monkeypatch.setattr(refresh, "EntsoeClient", Entsoe)
    monkeypatch.setattr(refresh, "fetch_market_proxies", lambda start, end: market)
    output = tmp_path / "snapshot.parquet"
    metadata = refresh_snapshot(
        start=str(dates.min().date()),
        end=str(dates.max().date()),
        output_path=output,
        gie_api_key="gie",
        entsoe_api_key="entsoe",
    )
    assert output.exists()
    assert metadata["synthetic_values"] == 0
    sidecar = json.loads(output.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert sidecar["snapshot_sha256"] == metadata["snapshot_sha256"]
