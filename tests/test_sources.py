from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from energy_market.sources import weather
from energy_market.sources.entsoe import EntsoeClient
from energy_market.sources.gie import AGSI_URL, GieClient
from energy_market.sources.market import fetch_market_proxies, fetch_yahoo_close
from energy_market.sources.smard import FILTERS, SmardClient, SourceFetchError
from energy_market.sources.weather import OpenMeteoClient


class FakeResponse:
    def __init__(self, payload, status: int = 200):
        self.payload = payload
        self.status = status

    def json(self):
        return self.payload

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")


def test_smard_verified_ids_and_fetch() -> None:
    assert FILTERS["wind_onshore_actual_mwh"] == 4067
    assert FILTERS["solar_actual_mwh"] == 4068

    class Session:
        def get(self, url, timeout):
            if "index_day" in url:
                return FakeResponse({"timestamps": [1]})
            return FakeResponse({"series": [[1514761200000, 10.0], [1514847600000, 20.0]]})

    client = SmardClient()
    client.session = Session()
    series = client.fetch_series("wind_onshore_actual_mwh", "2018-01-01", "2018-01-02")
    assert series.tolist() == [10.0, 20.0]
    with pytest.raises(ValueError, match="unknown"):
        client.fetch_series("not-a-series", "2018-01-01", "2018-01-02")


def test_smard_solar_fallback_and_snapshot() -> None:
    class Session:
        def get(self, url, timeout):
            if "index_day" in url:
                return FakeResponse({"timestamps": [1]})
            if "/125_DE_day_" in url:
                return FakeResponse({"series": []})
            return FakeResponse({"series": [[1514761200000, 5.0]]})

    client = SmardClient()
    client.session = Session()
    assert client.fetch_series("solar_forecast_mwh", "2018-01-01", "2018-01-01").iloc[0] == 5
    snapshot = client.fetch_power_snapshot("2018-01-01", "2018-01-01")
    assert "renewables_actual_mwh" in snapshot
    assert "renewables_forecast_mwh" in snapshot


def test_smard_empty_raises() -> None:
    class Session:
        def get(self, url, timeout):
            return FakeResponse({"timestamps": []})

    client = SmardClient()
    client.session = Session()
    with pytest.raises(SourceFetchError, match="no observations"):
        client.fetch_series("day_ahead_price_eur_mwh", "2018-01-01", "2018-01-02")
    with pytest.raises(SourceFetchError, match="no usable"):
        client.fetch_power_snapshot("2018-01-01", "2018-01-02")


def test_gie_requires_key_and_parses_strict_fields() -> None:
    with pytest.raises(ValueError, match="real GIE"):
        GieClient("DEMO")

    class Session:
        def __init__(self) -> None:
            self.headers = {}

        def get(self, url, params, timeout):
            if url == AGSI_URL:
                rows = [{"gasDayStart": "2020-01-01", "full": "50"}]
            else:
                rows = [{"gasDayStart": "2020-01-01", "sendOut": "900"}]
            return FakeResponse({"data": rows, "last_page": 1})

    client = GieClient.__new__(GieClient)
    client.api_key = "key"
    client.timeout_seconds = 30
    client.session = Session()
    assert client.fetch_storage("2020-01-01", "2020-01-01").iloc[0, 0] == 0.5
    assert client.fetch_lng_sendout("2020-01-01", "2020-01-01").iloc[0, 0] == 900


def test_gie_capacity_weighting_and_errors() -> None:
    class Session:
        def __init__(self) -> None:
            self.headers = {}

        def get(self, url, params, timeout):
            country = params.get("country")
            if country == "A":
                rows = [
                    {
                        "gasDayStart": "2020-01-01",
                        "gasInStorage": 90,
                        "workingGasVolume": 100,
                    }
                ]
            elif country == "B":
                rows = [
                    {
                        "gasDayStart": "2020-01-01",
                        "gasInStorage": 10,
                        "workingGasVolume": 100,
                    }
                ]
            else:
                rows = []
            return FakeResponse({"data": rows, "last_page": 1})

    client = GieClient.__new__(GieClient)
    client.timeout_seconds = 30
    client.session = Session()
    weighted = client.fetch_capacity_weighted_storage("2020-01-01", "2020-01-01", ("A", "B"))
    assert weighted.iloc[0, 0] == 0.5
    with pytest.raises(SourceFetchError, match="no data"):
        client.fetch_capacity_weighted_storage("2020-01-01", "2020-01-01", ("C",))

    class EmptySession:
        def __init__(self) -> None:
            self.headers = {}

        def get(self, url, params, timeout):
            return FakeResponse({"data": [], "last_page": 1})

    client.session = EmptySession()
    with pytest.raises(SourceFetchError, match="no EU"):
        client.fetch_storage("2020-01-01", "2020-01-01")
    with pytest.raises(SourceFetchError, match="no EU"):
        client.fetch_lng_sendout("2020-01-01", "2020-01-01")


def test_weather_weighted_actuals(monkeypatch) -> None:
    payload = {
        "daily": {
            "time": ["2020-01-01", "2020-01-02"],
            "temperature_2m_mean": [5.5, 15.5],
            "wind_speed_10m_max": [4.0, 6.0],
        }
    }
    monkeypatch.setattr(weather.requests, "get", lambda *args, **kwargs: FakeResponse(payload))
    result = OpenMeteoClient().fetch("2020-01-01", "2020-01-02")
    assert result["wx_hdd"].tolist() == [10.0, 0.0]
    assert result.index.name == "observation_date"

    monkeypatch.setattr(
        weather.requests, "get", lambda *args, **kwargs: FakeResponse({"daily": {}})
    )
    with pytest.raises(SourceFetchError, match="no observations"):
        OpenMeteoClient().fetch("2020-01-01", "2020-01-02")


def test_market_proxy_has_observed_rows_only(monkeypatch) -> None:
    index = pd.bdate_range("2020-01-01", periods=3)
    frame = pd.DataFrame({"Close": [10.0, 11.0, 12.0]}, index=index)
    fake_yf = SimpleNamespace(download=lambda *args, **kwargs: frame.copy())
    monkeypatch.setitem(sys.modules, "yfinance", fake_yf)
    close = fetch_yahoo_close("TTF=F", "2020-01-01", "2020-01-10", "ttf")
    assert len(close) == 3
    proxies = fetch_market_proxies("2020-01-01", "2020-01-10")
    assert list(proxies.columns) == ["ttf_front_month_proxy", "eua_etc_proxy"]

    monkeypatch.setitem(
        sys.modules,
        "yfinance",
        SimpleNamespace(download=lambda *args, **kwargs: pd.DataFrame()),
    )
    with pytest.raises(SourceFetchError, match="no observations"):
        fetch_yahoo_close("TTF=F", "2020-01-01", "2020-01-10", "ttf")


def test_entsoe_strict_adapter(monkeypatch) -> None:
    with pytest.raises(ValueError, match="real ENTSO-E"):
        EntsoeClient("DEMO")

    index = pd.date_range("2020-01-01", periods=48, freq="h", tz="Europe/Brussels")

    class Client:
        def __init__(self, api_key):
            self.api_key = api_key

        def query_day_ahead_prices(self, area, start, end):
            return pd.Series(np.arange(48, dtype=float), index=index)

    monkeypatch.setitem(sys.modules, "entsoe", SimpleNamespace(EntsoePandasClient=Client))
    client = EntsoeClient("key")
    daily = client.fetch_day_ahead_prices("DE", "2020-01-01", "2020-01-02")
    assert daily.name == "power_price_DE_eur_mwh"
    assert len(daily) == 2
