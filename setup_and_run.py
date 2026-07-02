#!/usr/bin/env python3
"""
setup_and_run.py
================
Complete one-command setup and data fetch for the European Energy Signal System.
Run this on your local machine (not in any restricted sandbox).

What this does:
  1. Verifies GIE API key works
  2. Fetches 7 years of real European gas storage data (GIE AGSI+)
  3. Fetches 7 years of real LNG send-out data (GIE ALSI)
  4. Fetches real Open-Meteo weather / HDD data
  5. Fetches TTF gas prices and EUA carbon from Yahoo Finance
  6. Fetches German power prices + renewables from SMARD (no key needed)
  7. Runs all statistical analysis on real data
  8. Prints full findings and launches dashboard

Usage:
    python setup_and_run.py
    python setup_and_run.py --refresh   # Force re-fetch all data
    python setup_and_run.py --skip-dash # Skip launching dashboard
    python setup_and_run.py --refresh --real-only
"""

import sys, os, subprocess, argparse, time
import pandas as pd
import requests

# ─── Colours for terminal output ──────────────────────────────────────────────
G = "\033[92m"   # Green
R = "\033[91m"   # Red
Y = "\033[93m"   # Yellow
B = "\033[94m"   # Blue
W = "\033[0m"    # Reset


def ok(msg):    print(f"{G}  ✓ {msg}{W}")
def warn(msg):  print(f"{Y}  ⚠ {msg}{W}")
def err(msg):   print(f"{R}  ✗ {msg}{W}")
def info(msg):  print(f"{B}  → {msg}{W}")
def section(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")


def mask_key(key: str) -> str:
    """Show enough of a key for debugging without leaking credentials."""
    if key in ("DEMO", "", None):
        return "DEMO"
    if len(key) <= 8:
        return f"{key[:2]}...{key[-2:]}"
    return f"{key[:4]}...{key[-4:]}"


def check_gie_api(key: str) -> bool:
    """Verify the GIE API key is valid by making a small test request."""
    if key in ("DEMO", "", None):
        return False
    try:
        r = requests.get(
            "https://agsi.gie.eu/api",
            headers={"x-key": key},
            params={"country": "DE", "from": "2024-01-01", "to": "2024-01-05", "size": 10},
            timeout=20,
        )
        if r.status_code == 200:
            try:
                data = r.json()
                # Check multiple possible response structures
                has_data = (
                    (isinstance(data.get("data"), list) and len(data["data"]) > 0) or
                    (isinstance(data, list) and len(data) > 0) or
                    ("gas_day" in str(data)[:200]) or
                    ("full" in str(data)[:200]) or
                    ("storage" in str(data)[:200].lower())
                )
                if has_data:
                    return True
                else:
                    warn(f"GIE returned 200 but data structure unclear. Pipeline will attempt full fetch.")
                    info(f"Response keys: {list(data.keys()) if isinstance(data,dict) else type(data)}")
                    return True  # Still attempt — pipeline handles multiple formats
            except Exception:
                return True  # 200 status, attempt the full fetch
        elif r.status_code == 401:
            err("GIE API key is invalid or expired")
        elif r.status_code == 403:
            err("GIE API key not authorised (check account at agsi.gie.eu)")
        else:
            warn(f"GIE response: {r.status_code}")
    except requests.exceptions.ConnectionError:
        warn("Cannot reach agsi.gie.eu — check internet connection")
    except Exception as e:
        warn(f"GIE check failed: {e}")
    return False


def check_smard() -> bool:
    """Verify SMARD API is reachable (no key required)."""
    try:
        r = requests.get(
            "https://www.smard.de/app/chart_data/4169/DE/index_hour.json",
            timeout=20,
        )
        return r.status_code == 200
    except Exception:
        return False


def check_yahoo() -> bool:
    """Quick check that Yahoo Finance is reachable."""
    try:
        r = requests.get("https://finance.yahoo.com", timeout=10)
        return r.status_code == 200
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh",   action="store_true", help="Force re-fetch all data")
    parser.add_argument("--skip-dash", action="store_true", help="Skip launching dashboard")
    parser.add_argument(
        "--real-only",
        action="store_true",
        help="Fail instead of using synthetic demo fallback for unavailable sources",
    )
    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════════╗
║       EUROPEAN ENERGY SIGNAL SYSTEM — SETUP & RUN       ║
║   Physical Market Signals → TTF Price Discovery          ║
╚══════════════════════════════════════════════════════════╝
    """)

    # ── 1. API Connectivity ────────────────────────────────────────────
    section("1. Checking API Connectivity")

    import config
    gie_key = config.GIE_API_KEY

    info(f"GIE API key: {mask_key(gie_key)}")
    if gie_key in ("DEMO", "", None):
        gie_live = False
        warn("GIE API key not set — demo mode will use synthetic storage/LNG fallback")
        info("Set GIE_API_KEY in a local .env file to fetch live AGSI+/ALSI data")
    else:
        gie_live = check_gie_api(gie_key)
    if gie_live:
        ok("GIE API key valid — real storage and LNG data available")
    elif gie_key not in ("DEMO", "", None):
        warn("GIE API check failed — pipeline will attempt live fetch, then fall back if needed")
        info("Check your .env value and GIE account permissions if live storage data is expected")

    smard_live = check_smard()
    if smard_live:
        ok("SMARD API reachable — real German power + renewables available")
    else:
        warn("SMARD unavailable — synthetic power data will be used")

    yahoo_live = check_yahoo()
    if yahoo_live:
        ok("Yahoo Finance reachable — real TTF + EUA prices available")
    else:
        warn("Yahoo Finance unavailable — synthetic prices will be used")

    # ENTSO-E
    entsoe_key = config.ENTSOE_API_KEY
    if entsoe_key not in ("DEMO", "", None):
        ok(f"ENTSO-E key configured — multi-country power data available")
    else:
        warn("ENTSO-E key not yet set — using SMARD (Germany) as substitute")
        info("Register free at: https://transparency.entsoe.eu")
        info("Set: export ENTSOE_API_KEY='your_key' when received")

    # ── 2. Fetch Data ─────────────────────────────────────────────────
    section("2. Fetching Data")
    info("This may take 2–5 minutes for the initial 7-year fetch...")

    from data.pipeline import DataPipeline
    pipe   = DataPipeline(allow_synthetic_fallback=False if args.real_only else None)
    master = pipe.run(force_refresh=args.refresh)
    status = pipe.get_data_status()

    print()
    print("  Data source status:")
    for src, state in status.items():
        icon = "✓ REAL" if state == "real" else ("~ MIXED" if "fill" in state else "~ SYNTHETIC")
        colour = G if state == "real" else Y
        print(f"  {colour}  {src:16s}: {icon}{W}")

    real_count = sum(1 for v in status.values() if v == "real")
    total      = len(status)
    print(f"\n  {real_count}/{total} data sources running on real market data")

    # ── 3. Statistical Analysis ───────────────────────────────────────
    section("3. Running Full Analysis")

    from signals.signals import build_composite_signal
    from analysis.analysis import (
        run_granger_tests, run_regime_analysis,
        run_nonlinearity_test, run_spark_spread_analysis,
        run_cross_country_analysis, OPTIMAL_LAG,
    )
    from strategy.strategy import run_backtest, compute_performance

    signals = build_composite_signal(master)
    print(f"\n  Signals built: {len(signals):,} observations")
    print(f"  Regime distribution:")
    for r, n in signals["regime"].value_counts().items():
        print(f"    {r:12s}: {n:4d} days ({n/len(signals):.0%})")

    # Granger
    print("\n  Running Granger causality tests...")
    g = run_granger_tests(master, signals, max_lag=10)
    sigs = []
    best = None
    if not g.empty:
        cg   = g[g["signal"] == "composite"]
        sigs = cg[cg["significant"]]["lag_days"].tolist()
        raw_sigs = cg[cg["significant_uncorrected"]]["lag_days"].tolist()
        best = cg.loc[cg["p_value"].idxmin()]
        print(f"  Raw p<0.05 lags:      {raw_sigs}")
        print(f"  FDR-significant lags: {sigs}")
        print(f"  Best raw p: {best['p_value']:.4f} | "
              f"FDR p: {best['p_value_fdr']:.4f} | "
              f"lag {int(best['lag_days'])} days")

    # Backtest
    print("\n  Running walk-forward backtest...")
    bt   = run_backtest(master, signals)
    perf = compute_performance(bt)
    if perf:
        o = perf["overall"]
        print(f"  Sharpe: {o['sharpe_ratio']:.3f}  |  "
              f"Ann Return: {o['ann_return_pct']:+.2f}%  |  "
              f"Max DD: {o['max_drawdown_pct']:.2f}%")

    # ── 4. Summary ────────────────────────────────────────────────────
    section("4. Key Findings")

    nl = run_nonlinearity_test(master, signals)
    ss = run_spark_spread_analysis(master)
    by_regime = perf.get("by_regime", pd.DataFrame()) if perf else pd.DataFrame()
    if not by_regime.empty and "scarcity" in set(by_regime["regime"]):
        scarcity_sharpe = by_regime.set_index("regime")["sharpe"].get("scarcity")
        scarcity_text = f"{scarcity_sharpe:.3f}"
    else:
        scarcity_text = "N/A"

    storage_mode = "live GIE" if status.get("storage") == "real" else "synthetic fallback"
    lng_mode = "live GIE" if status.get("lng") == "real" else "synthetic fallback"
    raw_sigs = cg[cg["significant_uncorrected"]]["lag_days"].tolist() if not g.empty else []
    lag_str = f"{min(sigs)}–{max(sigs)}" if sigs else (
        f"raw-only {min(raw_sigs)}–{max(raw_sigs)}" if raw_sigs else "no 5% composite lags"
    )
    p_text = (
        f"best raw p={best['p_value']:.4f}, FDR p={best['p_value_fdr']:.4f}"
        if best is not None else "no p-value"
    )
    significance_note = (
        "FDR-significant but modest"
        if sigs else
        "raw evidence only; not robust after FDR correction"
    )

    print(f"""
  FINDING 1 — Physical-Financial Lead-Lag
    Composite result: {lag_str} ({p_text}); {significance_note}.
    Storage data: {storage_mode}. LNG data: {lng_mode}.

  FINDING 2 — 2022 Energy Crisis (Scarcity Regime)
    Backtest Sharpe in scarcity regime: {scarcity_text}
    This is reported as research validation, not a live trading claim.

  FINDING 3 — Non-Linear Price Impact
    Asymmetry ratio: {nl.get('asymmetry_ratio', 0):.2f}× over {OPTIMAL_LAG} days.
    Welch test p-value: {nl.get('p_value', float('nan')):.3f}

  FINDING 4 — Clean Spark Spread
    Pre-crisis: {ss.get('by_period',{}).get('pre_crisis',{}).get('mean', 0):+.1f} €/MWh
    Crisis:     {ss.get('by_period',{}).get('crisis',{}).get('mean', 0):+.1f} €/MWh
    Post-crisis:{ss.get('by_period',{}).get('post_crisis',{}).get('mean', 0):+.1f} €/MWh
    """)

    # ── 5. Launch dashboard ───────────────────────────────────────────
    if not args.skip_dash:
        section("5. Launching Live Dashboard")
        ok("Starting Streamlit dashboard at http://localhost:8501")
        info("Press Ctrl+C to stop")
        time.sleep(1)
        subprocess.run(["streamlit", "run", "dashboard.py"], check=False)


if __name__ == "__main__":
    main()
