"""
Unit Tests — European Energy Signal System
==========================================
Tests covering synthetic data, signal construction, statistical analysis,
strategy mechanics, data integrity, and methodology guardrails.

Run: python -m pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
import sys, os
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.synthetic import generate_all_data
from signals.signals import (
    storage_deviation_index, lng_surprise_index,
    heating_demand_anomaly, renewable_surprise_index,
    build_composite_signal, _raw_storage_zscore,
)
from strategy.strategy import (
    run_backtest, compute_performance, StrategyConfig,
)
from analysis.analysis import (
    run_granger_tests, run_nonlinearity_test,
    run_regime_analysis, run_spark_spread_analysis, compute_spark_spread,
    run_cross_country_analysis,
    run_stationarity_tests, run_signal_diagnostics,
    run_scarcity_risk_analysis, build_scarcity_risk_dataset,
    _forward_cumulative_return, _forward_realised_volatility,
    FORWARD_RETURN_HORIZON, OPTIMAL_LAG, SCARCITY_RISK_HORIZON,
)
from data.pipeline import DataPipeline
from data.sources.entsoe import ENTSOEClient
from data.sources.weather_commodities import CommoditiesClient
from config import SIGNAL_HOLDING_PERIOD
from research_outputs import load_research_outputs


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic():
    return generate_all_data("2018-01-01", "2024-12-31", seed=42)


@pytest.fixture(scope="module")
def master(synthetic):
    """Build master DataFrame matching pipeline output."""
    s = synthetic
    df = pd.concat([
        s["storage"],
        s["lng"].add_prefix("lng_"),
        s["power"],
        s["carbon"].rename(columns={"price": "carbon_price"}),
        s["weather"].add_prefix("wx_"),
    ], axis=1)
    df["ttf_price"]      = s["ttf"]["price"]
    df["ttf_log_return"] = s["ttf"]["log_return"]
    return df


@pytest.fixture(scope="module")
def signals(master):
    return build_composite_signal(master)


@pytest.fixture(scope="module")
def backtest(master, signals):
    return run_backtest(master, signals, StrategyConfig())


# ── 1. Synthetic Data ─────────────────────────────────────────────────────

class TestSyntheticData:

    def test_all_keys_present(self, synthetic):
        for key in ["storage", "ttf", "power", "carbon", "lng", "weather"]:
            assert key in synthetic, f"Missing key: {key}"

    def test_correct_length(self, synthetic):
        n = len(pd.date_range("2018-01-01", "2024-12-31"))
        for k, df in synthetic.items():
            assert len(df) == n, f"{k}: expected {n} rows, got {len(df)}"

    def test_datetime_index(self, synthetic):
        for k, df in synthetic.items():
            assert isinstance(df.index, pd.DatetimeIndex), f"{k}: not DatetimeIndex"

    def test_storage_bounds(self, synthetic):
        s = synthetic["storage"]["storage_pct"]
        assert s.min() >= 0.0 and s.max() <= 1.0

    def test_ttf_positive(self, synthetic):
        assert (synthetic["ttf"]["price"] > 0).all()

    def test_crisis_visible_in_prices(self, synthetic):
        ttf = synthetic["ttf"]["price"]
        assert ttf["2022"].mean() > ttf["2019"].mean() * 2, \
            "2022 crisis should produce substantially higher TTF prices"

    def test_crisis_visible_in_storage(self, synthetic):
        stor = synthetic["storage"]["storage_pct"]
        assert stor["2022"].mean() < stor["2019"].mean(), \
            "2022 storage should be below 2019 levels"

    def test_temperature_seasonal(self, synthetic):
        temp = synthetic["weather"]["temperature"]
        assert temp[temp.index.month == 1].mean() < temp[temp.index.month == 7].mean()

    def test_lag_in_ttf(self, master):
        """
        Core property: storage deviation should Granger-cause TTF log-returns
        at the lag we build in (5 days). Test on fully processed master data.
        """
        from statsmodels.tsa.stattools import grangercausalitytests
        from signals.signals import storage_deviation_index
        sdi  = storage_deviation_index(master)
        ret  = master["ttf_log_return"]
        data = pd.DataFrame({"ret": ret, "sdi": sdi}).dropna()
        res  = grangercausalitytests(data[["ret","sdi"]], maxlag=7, verbose=False)
        # At least one lag 3-7 should be significant
        ps   = [res[l][0]["ssr_ftest"][1] for l in range(3, 8)]
        assert min(ps) < 0.05, \
            f"SDI should Granger-cause TTF returns at lags 3–7 (min p={min(ps):.4f})"

    def test_three_storage_regimes_exist(self, synthetic):
        """Both above-seasonal and below-seasonal periods must exist."""
        dev = synthetic["storage"]["deviation"]
        assert (dev > 1.0).any(),  "No oversupply observations (dev > 1σ)"
        assert (dev < -1.0).any(), "No scarcity observations  (dev < -1σ)"


# ── 2. Signal Construction ────────────────────────────────────────────────

class TestSignals:

    def test_sdi_length(self, master):
        assert len(storage_deviation_index(master)) == len(master)

    def test_sdi_positive_during_crisis(self, master):
        """SDI should be positive (bullish) when storage is below seasonal norm."""
        sdi    = storage_deviation_index(master)
        crisis = sdi["2022-06-01":"2022-09-30"].dropna()
        assert crisis.mean() > 0, "SDI should be positive (bullish) during 2022 storage crisis"

    def test_regime_scarcity_in_crisis(self, signals):
        """2022 crisis period should be classified as scarcity."""
        crisis_regime = signals.loc["2022-06-01":"2022-09-30", "regime"]
        scarcity_frac = (crisis_regime == "scarcity").mean()
        assert scarcity_frac > 0.5, \
            f"Most of mid-2022 should be 'scarcity', got {scarcity_frac:.0%}"

    def test_regime_oversupply_exists(self, signals):
        """Post-crisis and early 2019 should produce oversupply regime."""
        assert "oversupply" in signals["regime"].values, \
            "No oversupply regime detected — check storage generation"

    def test_all_three_regimes(self, signals):
        regimes = set(signals["regime"].unique())
        assert regimes == {"scarcity","normal","oversupply"}, \
            f"Expected 3 regimes, got: {regimes}"

    def test_composite_present(self, signals):
        for col in ["sdi","lng_surprise","hdd_anomaly","renewable_surprise","composite"]:
            assert col in signals.columns, f"Missing: {col}"

    def test_composite_bounded(self, signals):
        comp = signals["composite"].dropna().iloc[252:]
        assert comp.abs().max() < 10, "Composite has extreme outliers"

    def test_no_double_normalisation(self, signals):
        """Composite should not be double Z-normalised — std should be ~0.7–1.3."""
        comp = signals["composite"].dropna().iloc[252:]
        assert 0.5 < comp.std() < 2.0, \
            f"Composite std={comp.std():.3f} suggests normalisation issue"

    def test_signal_diagnostics_disclose_storage_dominance(self, signals):
        diag = run_signal_diagnostics(signals)
        assert "component_summary" in diag
        assert "metadata" in diag
        meta = diag["metadata"]
        assert meta["storage_weight_pct"] >= 80.0
        assert meta["composite_sdi_corr"] > 0.90

    def test_regime_uses_correct_direction(self, signals, master):
        """Oversupply should occur when storage is HIGH, not LOW."""
        raw_z   = _raw_storage_zscore(master)
        overlap = signals.index.intersection(raw_z.index)
        surplus = signals.loc[overlap, "regime"] == "oversupply"
        if surplus.any():
            assert raw_z.loc[overlap][surplus].mean() > 0, \
                "Oversupply regime should coincide with ABOVE-average storage"

    def test_storage_signal_ignores_precomputed_deviation(self, master):
        """
        Precomputed deviation columns may be full-sample seasonal estimates.
        The signal must recompute storage Z-scores from storage_pct only.
        """
        poisoned = master.copy()
        poisoned["deviation"] = np.linspace(-100.0, 100.0, len(poisoned))

        original_sdi = storage_deviation_index(master)
        poisoned_sdi = storage_deviation_index(poisoned)

        pd.testing.assert_series_equal(original_sdi, poisoned_sdi)

    def test_regime_classification_ignores_precomputed_deviation(self, master):
        poisoned = master.copy()
        poisoned["deviation"] = 100.0

        original = _raw_storage_zscore(master)
        poisoned_raw = _raw_storage_zscore(poisoned)

        pd.testing.assert_series_equal(original, poisoned_raw)

    def test_lng_surprise_length(self, master):
        assert len(lng_surprise_index(master)) == len(master)

    def test_hdd_anomaly_winter(self, master):
        hdd = heating_demand_anomaly(master)
        assert not hdd.isnull().all(), "HDD anomaly is all NaN"

    def test_hdd_signal_ignores_precomputed_anomaly(self, master):
        poisoned = master.copy()
        poisoned["wx_hdd_anomaly"] = np.linspace(-100.0, 100.0, len(poisoned))

        original = heating_demand_anomaly(master)
        poisoned_signal = heating_demand_anomaly(poisoned)

        pd.testing.assert_series_equal(original, poisoned_signal)


# ── 3. Statistical Analysis ───────────────────────────────────────────────

class TestAnalysis:

    def test_granger_returns_dataframe(self, master, signals):
        g = run_granger_tests(master, signals, max_lag=5)
        assert isinstance(g, pd.DataFrame)
        assert not g.empty
        for col in ["p_value", "p_value_fdr", "significant_uncorrected", "significant"]:
            assert col in g.columns

    def test_granger_significant_at_key_lags(self, master, signals):
        """Synthetic control should have FDR-significant composite lags."""
        g    = run_granger_tests(master, signals, max_lag=7)
        cg   = g[(g["signal"] == "composite") & g["significant"]]
        lags = cg["lag_days"].tolist()
        assert any(2 <= l <= 7 for l in lags), \
            f"Expected significance at lags 2–7, got: {lags}"

    def test_granger_significance_uses_fdr_column(self, master, signals):
        g = run_granger_tests(master, signals, max_lag=7)
        expected = g["p_value_fdr"] < 0.05
        assert (g["significant"].astype(bool).values == expected.values).all()

    def test_nonlinearity_returns_result(self, master, signals):
        """Non-linearity test runs and returns a valid result dict."""
        nl = run_nonlinearity_test(master, signals)
        assert "asymmetry_ratio" in nl
        assert "interpretation" in nl
        assert nl["horizon_days"] == FORWARD_RETURN_HORIZON

    def test_forward_horizon_is_prespecified_strategy_horizon(self):
        assert FORWARD_RETURN_HORIZON == SIGNAL_HOLDING_PERIOD
        assert OPTIMAL_LAG == FORWARD_RETURN_HORIZON

    def test_forward_return_is_cumulative_horizon(self):
        """Forward-return tests should use t+1 through t+h, not one shifted day."""
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        master = pd.DataFrame(
            {"ttf_log_return": [0.00, 0.01, 0.02, 0.03, 0.04]},
            index=idx,
        )
        fwd = _forward_cumulative_return(master, horizon=3)
        assert np.isclose(fwd.iloc[0], 0.01 + 0.02 + 0.03)
        assert np.isclose(fwd.iloc[1], 0.02 + 0.03 + 0.04)
        assert fwd.iloc[-1:].isna().all()

    def test_forward_realised_volatility_uses_future_window(self):
        """Volatility target should use returns t+1 through t+h only."""
        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        master = pd.DataFrame(
            {"ttf_log_return": [0.00, 0.01, 0.02, 0.03, 0.04]},
            index=idx,
        )
        vol = _forward_realised_volatility(master, horizon=3)
        expected = np.std([0.01, 0.02, 0.03], ddof=0) * np.sqrt(3)
        assert np.isclose(vol.iloc[0], expected)
        assert vol.iloc[-1:].isna().all()

    def test_scarcity_risk_analysis_outputs_result_tables(self, master, signals):
        risk = run_scarcity_risk_analysis(master, signals)
        assert "feature_results" in risk
        assert "target_summary" in risk
        assert "robustness" in risk
        assert not risk["feature_results"].empty
        assert not risk["robustness"].empty
        assert set(risk["target_summary"]["target"]) == {
            f"Next-week realised volatility ({SCARCITY_RISK_HORIZON}d)",
            f"Large-move probability ({SCARCITY_RISK_HORIZON}d)",
        }

    def test_scarcity_risk_features_ignore_precomputed_deviation(self, master, signals):
        poisoned = master.copy()
        poisoned["deviation"] = np.linspace(100.0, -100.0, len(poisoned))
        poisoned["seasonal_avg"] = np.linspace(0.0, 1.0, len(poisoned))

        original = build_scarcity_risk_dataset(master, signals)
        poisoned_data = build_scarcity_risk_dataset(poisoned, signals)

        cols = ["scarcity_z", "scarcity_z_change_7d", "withdrawal_pressure_7d"]
        pd.testing.assert_frame_equal(original[cols], poisoned_data[cols])

    def test_scarcity_risk_features_do_not_use_future_storage(self, master, signals):
        modified = master.copy()
        modified.loc["2023-01-01":, "storage_pct"] = (
            modified.loc["2023-01-01":, "storage_pct"].iloc[::-1].to_numpy()
        )

        original = build_scarcity_risk_dataset(master, signals=None)
        changed = build_scarcity_risk_dataset(modified, signals=None)
        cols = ["scarcity_z", "scarcity_z_change_7d", "withdrawal_pressure_7d"]
        prefix = original.loc[: "2022-12-31", cols]
        changed_prefix = changed.loc[: "2022-12-31", cols]

        pd.testing.assert_frame_equal(prefix, changed_prefix)

    def test_regime_analysis_uses_named_forward_horizon(self, master, signals):
        ra = run_regime_analysis(master, signals)
        stats = ra.get("signal_stats", pd.DataFrame())
        assert not stats.empty
        assert f"fwd_{FORWARD_RETURN_HORIZON}d_corr" in stats.columns

    def test_stationarity_tests_cover_granger_inputs(self, master, signals):
        stationarity = run_stationarity_tests(master, signals)
        assert not stationarity.empty
        assert {"ttf_log_return", "composite", "sdi"}.issubset(
            set(stationarity["series"])
        )
        assert "stationarity_pass" in stationarity.columns

    def test_cross_country_analysis_uses_all_available_power_markets(self, master, signals):
        """ENTSO-E validation should automatically include additional markets."""
        amended = master.copy()
        amended["price_BE"] = amended["price_DE"] * 0.98
        amended["price_IT"] = amended["price_DE"] * 1.05
        cc = run_cross_country_analysis(amended, signals)
        assert {"DE", "FR", "NL", "BE", "IT"}.issubset(set(cc["country"]))

    def test_spark_spread_realistic(self, master):
        ss = run_spark_spread_analysis(master)
        assert ss, "Spark spread analysis returned empty"
        mean = ss["overall"]["mean_eur_mwh"]
        assert -50 < mean < 50, f"Spark spread mean {mean} seems unrealistic"

    def test_spark_spread_crisis_negative(self, master):
        """During 2022 crisis, spark spread should be deeply negative."""
        bp = run_spark_spread_analysis(master).get("by_period", {})
        if "crisis" in bp:
            assert bp["crisis"]["mean"] < -20, \
                "Spark spread should be deeply negative during 2022 gas crisis"

    def test_spark_spread_pre_crisis_positive(self, master):
        bp = run_spark_spread_analysis(master).get("by_period", {})
        if "pre_crisis" in bp:
            assert bp["pre_crisis"]["mean"] > 0, \
                "Spark spread should be positive pre-crisis (gas generation profitable)"


# ── 4. Strategy ───────────────────────────────────────────────────────────

class TestStrategy:

    def test_backtest_runs(self, master, signals):
        """Backtest with fixed-horizon holding period produces daily results."""
        bt = run_backtest(master, signals, StrategyConfig())
        assert not bt.empty
        assert "net_pnl" in bt.columns
        assert "cum_net_pnl" in bt.columns
        assert "holding_period" in bt.columns

    def test_backtest_all_years(self, backtest):
        if not backtest.empty:
            years = sorted(backtest["test_year"].unique())
            assert len(years) >= 4, f"Expected >= 4 test years, got {years}"
            assert 2022 in years, "2022 crisis year missing from backtest"
            assert 2023 in years, "2023 normalisation year missing from backtest"

    def test_drawdown_non_positive(self, backtest):
        if not backtest.empty:
            assert (backtest["drawdown"] <= 1e-9).all()

    def test_performance_keys(self, backtest):
        p = compute_performance(backtest)
        if p:
            for k in ["sharpe_ratio","ann_return_pct","max_drawdown_pct","win_rate_pct"]:
                assert k in p["overall"], f"Missing metric: {k}"

    def test_by_year_complete(self, backtest):
        """All test years should appear in annual performance breakdown."""
        p = compute_performance(backtest)
        if p and not p["by_year"].empty:
            years = set(p["by_year"]["year"].astype(int))
            bt_years = set(backtest["test_year"].astype(int))
            assert years == bt_years, f"Years mismatch: {years} vs {bt_years}"

    def test_backtest_tracks_open_positions(self, backtest):
        """n_open should record actual overlapping positions, not stay at zero."""
        if not backtest.empty:
            assert "n_open" in backtest.columns
            assert backtest["n_open"].max() > 0

    def test_strategy_holding_period_uses_config(self, backtest):
        if not backtest.empty:
            periods = set(backtest["holding_period"].dropna().astype(int))
            assert periods == {SIGNAL_HOLDING_PERIOD}


# ── 5. Data Integrity ─────────────────────────────────────────────────────

class TestDataIntegrity:

    def test_required_columns(self, master):
        for col in ["storage_pct","ttf_price","ttf_log_return","price_DE"]:
            assert col in master.columns, f"Missing column: {col}"

    def test_monotonic_index(self, master):
        assert master.index.is_monotonic_increasing

    def test_no_duplicates(self, master):
        assert not master.index.duplicated().any()

    def test_no_future_dates(self, master):
        assert master.index.max() <= pd.Timestamp("2025-06-01")

    def test_historical_storage_baseline_uses_past_only(self):
        """
        Same day-of-year baseline should only use observations from prior years.
        This protects the project against look-ahead seasonal averages.
        """
        idx = pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"])
        storage = pd.Series([0.50, 0.60, 0.70, 0.80], index=idx)
        avg, deviation = DataPipeline()._historical_storage_baseline(storage)

        assert np.isclose(avg.loc["2022-01-01"], 0.55)
        assert np.isclose(avg.loc["2023-01-01"], 0.60)
        assert deviation.loc["2022-01-01"] > 0

    def test_real_only_mode_rejects_synthetic_gie_fallback(self, tmp_path):
        cfg = SimpleNamespace(
            GIE_API_KEY="DEMO",
            ENTSOE_API_KEY="DEMO",
            CACHE_DIR=str(tmp_path),
            DATA_START="2024-01-01",
            DATA_END="2024-01-10",
            ALLOW_SYNTHETIC_FALLBACK=False,
        )
        pipe = DataPipeline(config=cfg, allow_synthetic_fallback=False)
        with pytest.raises(RuntimeError, match="Real-only data mode"):
            pipe.run(start="2024-01-01", end="2024-01-10", force_refresh=True)

    def test_commodity_client_can_disable_synthetic_fill(self, monkeypatch):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")

        def fake_fetch(self, ticker, start, end, col_name):
            return pd.Series([10.0, 11.0], index=dates[-2:], name=col_name)

        monkeypatch.setattr(CommoditiesClient, "_fetch_yahoo", fake_fetch)
        df = CommoditiesClient().fetch_all(
            "2024-01-01",
            "2024-01-05",
            allow_synthetic_fill=False,
        )

        assert df["ttf_price"].iloc[:3].isna().all()
        assert df.attrs["synthetic_fill_used"] is False

    def test_commodity_client_marks_observed_market_days(self, monkeypatch):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")

        def fake_fetch(self, ticker, start, end, col_name):
            return pd.Series([10.0, 11.0], index=dates[[0, 3]], name=col_name)

        monkeypatch.setattr(CommoditiesClient, "_fetch_yahoo", fake_fetch)
        df = CommoditiesClient().fetch_all(
            "2024-01-01",
            "2024-01-05",
            allow_synthetic_fill=False,
        )

        assert df["ttf_observed"].tolist() == [True, False, False, True, False]
        assert df.attrs["synthetic_fill_counts"]["ttf"] == 0

    def test_entsoe_real_only_requires_api_key(self):
        client = ENTSOEClient("DEMO", allow_demo_fallback=False)
        with pytest.raises(RuntimeError, match="ENTSO-E API key"):
            client.fetch_day_ahead_prices("DE", "2024-01-01", "2024-01-05")

    def test_entsoe_core_area_mapping(self):
        assert ENTSOEClient.AREA_CODES["DE"] == "DE_LU"
        assert ENTSOEClient.AREA_CODES["IT"] == "IT_NORD"

    def test_entsoe_wind_solar_uses_actual_generation_endpoint(self):
        idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="Europe/Brussels")

        class FakeEntsoe:
            def __init__(self):
                self.actual_called = False
                self.forecast_called = False

            def query_generation(self, area, start, end, psr_type=None):
                self.actual_called = True
                return pd.DataFrame({
                    "Wind Onshore": np.ones(len(idx)) * 10,
                    "Wind Offshore": np.ones(len(idx)) * 5,
                    "Solar": np.ones(len(idx)) * 3,
                }, index=idx)

            def query_wind_and_solar_forecast(self, area, start, end, psr_type=None):
                self.forecast_called = True
                return pd.DataFrame({
                    "Wind Onshore": np.ones(len(idx)) * 8,
                    "Wind Offshore": np.ones(len(idx)) * 4,
                    "Solar": np.ones(len(idx)) * 2,
                }, index=idx)

        client = ENTSOEClient("DEMO")
        fake = FakeEntsoe()
        client.is_demo = False
        client._client = fake
        df = client.fetch_wind_solar("DE", "2024-01-01", "2024-01-02")

        assert fake.actual_called
        assert fake.forecast_called
        assert np.isclose(df["wind_actual"].iloc[0], 15.0)
        assert np.isclose(df["wind_forecast"].iloc[0], 12.0)


class TestDashboardQuality:

    def test_dashboard_uses_plotly_compatible_alpha_colours(self):
        """Plotly rejects #RRGGBBAA colours, so dashboard fills must use rgba()."""
        source = Path(__file__).resolve().parents[1].joinpath("dashboard.py").read_text()
        forbidden = ['+"22"', '+"28"', '+"40"', '+"44"', '+"55"']
        assert not any(token in source for token in forbidden)
        assert "hex_to_rgba(" in source

    def test_dashboard_uses_current_streamlit_width_api(self):
        source = Path(__file__).resolve().parents[1].joinpath("dashboard.py").read_text()
        assert "use_container_width=True" not in source

    def test_dashboard_loads_precomputed_outputs(self):
        source = Path(__file__).resolve().parents[1].joinpath("dashboard.py").read_text()
        assert "load_research_outputs" in source
        assert "run_all_analyses" not in source
        assert "run_backtest" not in source
        assert "DataPipeline" not in source


class TestResearchOutputs:

    def test_precomputed_outputs_load(self):
        bundle = load_research_outputs(recompute_if_missing=False)
        for key in ["master", "signals", "backtest", "perf", "stats", "spark_spread"]:
            assert key in bundle
        assert not bundle["signals"].empty
        assert not bundle["stats"]["granger"].empty
        assert not bundle["stats"]["stationarity"].empty
        assert "signal_diagnostics" in bundle["stats"]
        assert "scarcity_risk" in bundle["stats"]
        assert not bundle["stats"]["scarcity_risk"]["target_summary"].empty
        assert "robustness" in bundle["stats"]["scarcity_risk"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
