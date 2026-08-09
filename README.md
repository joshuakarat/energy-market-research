# Point-in-Time European Gas Market Research

[![CI](https://github.com/joshuakarat/energy-market-research/actions/workflows/ci.yml/badge.svg)](https://github.com/joshuakarat/energy-market-research/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-22C55E.svg)](LICENSE)

A reproducible quant-research system testing whether lagged European physical-gas
fundamentals improve short-horizon TTF volatility forecasts—and whether a simple
storage-regime rule survives costs, timing constraints, and parameter sensitivity.

The project is designed around a principle that matters more than a flattering
backtest: **a result is only useful if a skeptical reviewer can reproduce it and
identify exactly what was known at each timestamp.**

## Result in one minute

The primary forecasting hypothesis is a null. Across 804 purged walk-forward
five-session forecasts, adding storage features to a HAR benchmark changes QLIKE by
only **+0.18%** (95% moving-block interval **-3.21% to +4.05%**; HAC
**p = 0.918**). In 2024, the storage model is **4.88% worse** than HAR. Physical
features therefore do not demonstrate stable incremental forecast value in this
snapshot.

A separate, pre-specified storage-regime sanity check is more promising but remains
exploratory: **129 non-overlapping observed-session trades**, **0.95 Sharpe** after
**7 bps per side**, **-16.5% max drawdown**, and positive total return in all 24
threshold/holding/cost variants. It loses **4.2% in 2024**, exposing recent decay.
Because the market series is a free front-month proxy rather than a contract-level
futures panel, this is evidence for further investigation—not production alpha.

| Primary evidence | Result | Interpretation |
| --- | ---: | --- |
| Calendar observations | 2,557 (2018–2024) | Immutable historical snapshot |
| Observed TTF sessions | 1,760 | Weekend/holiday fills excluded from returns |
| Strictly OOS forecasts | 804 | Expanding window; five-session purge |
| HAR QLIKE | 0.4526 | Benchmark |
| HAR + storage QLIKE | 0.4518 | 0.18% lower loss; inconclusive |
| HAR + all physical QLIKE | 0.4504 | 0.49% lower loss; inconclusive |
| 2024 storage-model ΔQLIKE | -4.88% | Challenger deteriorates |

All numbers above are generated from the committed snapshot by `python run_analysis.py`.
Exact machine-readable results, uncertainty estimates, trade records, hashes, and the
environment manifest live in [`outputs/`](outputs/).

## What makes the research defensible

```mermaid
flowchart TD
    A["Six documented external feeds"] --> B["Immutable raw snapshot + SHA-256"]
    B --> C["Availability lag + observed-session join"]
    C --> D["Purged expanding-window HAR models"]
    D --> E["HAC tests + block-bootstrap intervals"]
    E --> F["Evidence bundle + dashboard"]
```

- **Point-in-time joins.** Physical observations are shifted by two calendar days
  before they can enter a TTF session. The raw observation date remains attached to
  every model row.
- **Exact market clock.** Returns are recomputed from consecutive observed closes.
  The pipeline never trades weekends or treats a forward-filled holiday price as a
  return observation.
- **Causal seasonality.** Storage and HDD baselines use only prior calendar years
  within a circular ±15-day seasonal window. The current year and future years are
  excluded.
- **Purged labels.** Every five-session target touching a test date is removed from
  training. Ridge penalties are chosen with gap-aware time-series CV inside each
  training window.
- **Dependence-robust inference.** QLIKE loss differences use HAC standard errors and
  a deterministic 10-session moving-block bootstrap; overlapping forecasts are never
  passed to an iid t-test.
- **Auditable strategy.** The backtest uses observed sessions, trailing volatility,
  non-overlapping positions, explicit per-side costs, a trade ledger, annual slices,
  and a 24-cell sensitivity grid.
- **Reproducible evidence.** Each run saves its input hash, configuration hash, Git
  revision, Python/package versions, and SHA-256 hash of every output artifact.

## Data audit: an important negative finding

The rebuild found that the original SMARD adapter labelled filter **1223 (brown coal)**
as onshore wind and filter **4067 (onshore wind)** as solar, then described an
unshifted rolling average of actual generation as a forecast. Those legacy columns are
quarantined and excluded from every feature, model, result, and CV claim.

The corrected strict adapter uses SMARD actual onshore wind 4067, offshore wind 1225,
solar 4068; forecast onshore wind 123, offshore wind 3791, solar 125/126; and combined
renewables forecast 5097. It raises on missing data instead of silently inserting
synthetic values. The full field-level decision is recorded in
[`DATA.md`](DATA.md) and [`data/source_catalog.json`](data/source_catalog.json).

## Research design

### Target

For observed TTF sessions, the target is the next five-session close-to-close variance:

$$
RV_{t,t+5} = \sum_{j=1}^{5} r_{t+j}^{2},
\qquad
r_t = \log(P_t / P_{t-1}).
$$

This is a daily-close variance proxy, not intraday realised variance.

### Models

| Model | Predictors | Purpose |
| --- | --- | --- |
| HAR | log 1-, 5-, and 22-session trailing squared-return means | Strong, interpretable benchmark |
| HAR + storage | HAR + causal storage scarcity + abnormal 7-day withdrawal pressure | Primary challenger |
| HAR + physical | HAR + storage + LNG shortfall + HDD anomaly | Context/ablation challenger |

Models forecast log variance. A training-sample Duan smearing factor maps predictions
back to variance units. Each model is refit every 21 sessions after a minimum 504-session
training window; penalties come from four-fold gap-aware time-series CV.

### Forecast evidence

| Period | HAR + storage ΔQLIKE | HAC p-value | Conclusion |
| --- | ---: | ---: | --- |
| Overall | +0.18% | 0.918 | No incremental evidence |
| 2021 | +1.24% | 0.770 | Inconclusive |
| 2022 | +0.04% | 0.989 | No difference |
| 2023 | +2.21% | 0.418 | Inconclusive |
| 2024 | -4.88% | 0.026 | Significantly worse |

Positive means the challenger has lower QLIKE than HAR. The year slices are diagnostics,
not separately corrected discoveries. Full tables and confidence intervals are in
[`forecast_metrics.csv`](outputs/forecast_metrics.csv) and
[`model_comparisons.csv`](outputs/model_comparisons.csv).

### Exploratory strategy audit

The rule is intentionally simple and fixed: long when causal storage scarcity is above
+1σ, short below -1σ, enter on an observed close after the availability lag, hold five
sessions, do not overlap trades, and scale to 1% daily volatility with leverage capped
at 1. Costs are 5 bps plus 2 bps slippage on each side.

| Year | Trades | Net return | Sharpe | Max drawdown |
| ---: | ---: | ---: | ---: | ---: |
| 2019 | 34 | +3.5% | 0.30 | -16.5% |
| 2020 | 22 | +16.5% | 1.15 | -12.6% |
| 2021 | 25 | +41.5% | 2.06 | -9.6% |
| 2022 | 9 | +14.0% | 1.02 | -5.8% |
| 2023 | 28 | +12.9% | 0.88 | -13.0% |
| 2024 | 11 | -4.2% | -0.63 | -9.3% |

The strategy result is retrospective and dominated by broad storage/price cycles. It
does not model individual TTF contracts, rolls, open-to-close execution, margin, market
impact, or intraday publication timestamps. It is deliberately not the primary claim.

## Reproduce everything

Python 3.11 or 3.12 is supported. The `uv.lock` file pins the complete environment.

```bash
git clone https://github.com/joshuakarat/energy-market-research.git
cd energy-market-research

# Recommended: exact locked environment
uv sync --all-extras --frozen
uv run pytest --cov=energy_market --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run energy-research

# Dashboard
uv run streamlit run dashboard.py
```

Standard `pip` and `make` entry points are also available:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[data,dashboard,dev]"
make quality test analysis
make dashboard
```

An optional strict refresh requires real GIE and ENTSO-E credentials and never falls
back to synthetic data:

```bash
export GIE_API_KEY="..."
export ENTSOE_API_KEY="..."
uv run energy-data-refresh --end 2026-07-31 --output data/downloads/refreshed.parquet
uv run energy-research --input data/downloads/refreshed.parquet --output outputs/refreshed
```

The analysis takes roughly 20–30 seconds on a laptop. It performs 2,000 moving-block
bootstrap draws by default. For a smoke test, pass `--bootstrap-samples 100`.

## Repository map

```text
.
├── src/energy_market/
│   ├── data.py                 snapshot contract and observed-session clock
│   ├── features.py             causal seasonality and as-of features
│   ├── forecasting.py          nested, purged expanding-window models
│   ├── evaluation.py           QLIKE, HAC tests, block bootstrap
│   ├── backtest.py             trade ledger, costs, sensitivity
│   ├── reporting.py            artifact hashes and run manifest
│   ├── cli.py                  end-to-end command
│   └── sources/                strict GIE/SMARD/ENTSO-E/weather/market adapters
├── data/
│   ├── raw/research_snapshot.parquet
│   └── source_catalog.json
├── docs/
│   ├── methodology.md
│   └── model_card.md
├── outputs/                    generated evidence bundle
├── tests/                      unit, leakage, source-contract and integration tests
├── dashboard.py               evidence-first Streamlit dashboard
├── pyproject.toml
└── uv.lock
```

## Scope and limitations

This repository demonstrates point-in-time research engineering and disciplined model
falsification. It does **not** claim live signals, causal identification, institutional
data quality, or deployable trading returns. The next economically meaningful upgrade
would be contract-level TTF futures with documented rolls and intraday release/execution
timestamps, followed by a genuinely untouched forward holdout.

See [`docs/methodology.md`](docs/methodology.md) for the full protocol,
[`docs/model_card.md`](docs/model_card.md) for intended use and failure modes, and
[`DATA.md`](DATA.md) for provenance and licensing.
