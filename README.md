# European Energy Signal System

Physical-market signal research for European natural gas and power markets.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-yellow)
![Dashboard](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)

This project tests whether physical commodity data, such as gas storage, LNG send-out,
weather demand, and renewable generation surprises, contains information about future
European TTF price direction and market fragility.

The emphasis is deliberately professional and research-oriented: the project separates
statistical evidence from trading performance, avoids look-ahead bias in seasonal
signals, and reports modest results honestly instead of presenting an overfit alpha story.

---

## Why This Project Exists

European gas markets are driven by physical constraints. Utilities, LNG operators, power
generators, and storage managers react to real-world information before that information
is always fully reflected in traded futures prices.

This project turns that idea into a reproducible research system:

- Build physical supply-demand signals from storage, LNG, weather, and renewables.
- Combine them into a transparent composite market-tightness indicator.
- Test whether lagged physical signals improve prediction of TTF log-returns,
  including multiple-testing correction.
- Analyse whether scarcity regimes behave differently from normal or oversupply regimes.
- Test whether high physical scarcity identifies next-week volatility and large-move risk.
- Validate the signal with a strict walk-forward fixed-horizon backtest.
- Visualise the full research workflow in a Streamlit dashboard.

---

## Current Saved Run: Headline Results

These results come from the saved 2018-2024 real-data research snapshot and can be
reproduced with:

```bash
python run_analysis.py
```

| Area | Result |
| --- | --- |
| Dataset | 2,557 daily observations from 2018-01-01 to 2024-12-31 |
| Data mode | Real-only run; no synthetic commodity/storage/power fallback used |
| Live sources | GIE AGSI+/ALSI, Open-Meteo, Yahoo TTF/EUA, SMARD, ENTSO-E DE/FR/NL/BE/IT |
| TTF coverage | Observed market days from 2018-01-02 to 2024-12-30; synthetic TTF fills = 0 |
| Composite signal | Storage-led composite; mean -0.042, standard deviation 1.341 |
| Storage dominance | Storage weight 85%; corr(composite, SDI) = 0.998; about 89% of weighted signal footprint |
| Granger causality | No composite lag is significant at raw 5%; best raw p=0.0848 at lag 3, FDR p=0.6252 |
| Stationarity | TTF returns pass ADF/KPSS; composite and SDI are borderline under ADF, so Granger evidence is treated cautiously |
| Regime split | Normal 50%, oversupply 37%, scarcity 14% |
| Non-linearity | Scarcity forward return +1.912% vs surplus -0.277% over fixed 7-day horizon; p=0.0001 |
| Scarcity risk | Headline next-week volatility test is positive but weak: +4.0% uplift, FDR p=0.6765 |
| Robustness | Excluding the crisis, high scarcity-Z days show +17.3% higher next-week realised volatility; FDR p=0.0006 |
| Power transmission | ENTSO-E cross-country power checks are FDR-significant for DE/FR/NL/BE/IT at lag 3 |
| Backtest | +0.68% annualised return, Sharpe 0.908, max drawdown -1.18% |
| Spark spread | Real EUA carbon coverage starts 2021-10-18; crisis -35.66 EUR/MWh, post-crisis -3.27 EUR/MWh |

The key interpretation is not "this is a finished trading strategy." The full
directional composite is not statistically robust after correction. The stronger and
more defensible conclusion is that physical tightness is economically meaningful in
scarcity regimes: price impact is asymmetric, volatility robustness is visible outside
the crisis period, and power-market transmission appears across multiple ENTSO-E
markets. The project therefore frames physical fundamentals as market-intelligence and
market-fragility indicators, not as a plug-and-play trading alpha.

Data note: the saved research snapshot is real-only. It uses no synthetic fallback in
the final outputs. Yahoo TTF and EUA data are free exchange-traded market series. The
pipeline records observed market-day coverage separately from short weekend/holiday
forward-fill; TTF has no calibrated synthetic fills in this run. The EUA series begins
on 2021-10-18, so clean spark spread results are intentionally reported from that date
onward rather than inventing pre-2021 carbon prices.

---

## Project Structure

```text
european-energy-signals/
├── config.py                         Central configuration and model assumptions
├── run_analysis.py                   End-to-end CLI analysis runner
├── research_outputs.py               Precomputed output builder/loader
├── setup_and_run.py                  Optional one-command local setup runner
├── dashboard.py                      Streamlit dashboard
├── requirements.txt                  Runtime dependencies
├── pyproject.toml                    Test and tooling configuration
├── Makefile                          Convenience commands
├── .env.example                      Safe template for local API credentials
├── .gitignore
├── .streamlit/
│   └── config.toml                   Dashboard theme configuration
├── LICENSE
│
├── data/
│   ├── pipeline.py                   Data orchestration, validation, cache handling
│   ├── synthetic.py                  Demo fallback data generator
│   ├── cache/                        Local cached market-data snapshot
│   └── sources/
│       ├── gie.py                    GIE AGSI+/ALSI storage and LNG clients
│       ├── entsoe.py                 ENTSO-E power-market client
│       ├── smard.py                  German SMARD power and renewables client
│       └── weather_commodities.py    Open-Meteo and Yahoo Finance clients
│
├── signals/
│   └── signals.py                    Signal construction and composite score
│
├── analysis/
│   └── analysis.py                   Granger, stationarity, regime, risk, spark spread analysis
│
├── strategy/
│   └── strategy.py                   Walk-forward fixed-horizon backtest
│
├── outputs/                          Precomputed dashboard/research artifacts
│   ├── granger_tests.csv
│   ├── performance_overall.json
│   ├── signals.parquet
│   └── ...
│
├── tests/
│   └── test_all.py                   Unit and methodology tests
│
└── .github/workflows/
    ├── ci.yml                        Test suite on push / pull request
    └── daily_update.yml              Optional scheduled data-cache refresh
```

---

## Signal Design

All signals follow the same sign convention:

```text
positive = bullish TTF pressure
negative = bearish TTF pressure
```

| Signal | Source | Mechanism | Current Weight |
| --- | --- | --- | --- |
| Storage Deviation Index | GIE AGSI+ | Below-seasonal storage implies scarcity and upward TTF pressure | 85% |
| LNG Surprise | GIE ALSI | Lower-than-expected LNG send-out tightens available supply | 5% |
| Heating Demand Anomaly | Open-Meteo | Colder weather increases gas demand for heating | 5% |
| Renewable Generation Surprise | SMARD / ENTSO-E | Wind/solar shortfalls increase gas-fired power demand | 5% |

The composite is intentionally storage-led because the current research evidence shows
storage is the strongest and most stable physical predictor. The other components remain
in the system because they represent real market mechanisms and provide useful context
for interpreting storage-led scarcity.

The current real-data diagnostic makes this explicit: the composite has a 0.998
correlation with SDI, and storage contributes about 89% of the weighted component
standard-deviation footprint. This is therefore best understood as a storage-led
research signal with LNG, weather, and renewables as secondary physical context, not as
an equal-weight four-factor model.

This is best framed as a **European gas storage lead-lag and scarcity-risk research
platform** with LNG, weather, renewables, power, and carbon included as secondary
physical context.

---

## Methodology

### 1. No-Lookahead Seasonal Baselines

Gas storage and weather are highly seasonal. A naive full-sample seasonal average would
leak future information into past signals. This project avoids that by building
day-of-year baselines using only observations available before each date, with a shifted
rolling fallback early in the sample.

Important rule: precomputed source-level `deviation` or weather-anomaly columns are
never trusted for backtesting signals. `signals.py` always recomputes the storage
Z-score from raw `storage_pct` and the heating-demand anomaly from raw HDD to prevent
future information from entering the signal.

### 2. Granger Causality

The Granger tests ask whether lagged physical signals improve the prediction of TTF
log-returns beyond an autoregressive baseline.

```text
H0: the physical signal does not Granger-cause TTF returns
```

Rejecting H0 does not prove true economic causality, but it is a useful test of whether
the lead-lag relationship is statistically visible. The project reports both raw p-values
and Benjamini-Hochberg FDR-adjusted p-values across tested signal/lag combinations.

Because Granger tests assume stationary inputs, the output snapshot also saves ADF and
KPSS diagnostics for TTF returns, physical signals, and ENTSO-E power returns. TTF and
power returns pass both checks in the current run. The composite and SDI are borderline
under ADF, so the project treats the Granger table as a diagnostic, not proof of a
tradable causal relationship.

In the current real-only run, the full composite has no raw p<0.05 Granger lag and no
FDR-significant directional result. That is intentionally reported as weak directional
evidence, not hidden behind an overfit trading story.

### 3. Regime Analysis

Markets are classified using the un-negated storage Z-score:

- Scarcity: storage below seasonal norm by more than 1 standard deviation.
- Normal: storage within +/-1 standard deviation.
- Oversupply: storage above seasonal norm by more than 1 standard deviation.

This lets the project test whether physical signals behave differently when storage
optionality is scarce.

### 4. Fixed Forward Horizon and Non-Linearity Test

The project uses a pre-specified 7-day forward-return horizon, matching the backtest
holding period. This horizon is not selected from the in-sample Granger table, avoiding
the circular structure of first finding the "best" lag and then using that same lag to
define the response target.

The non-linearity test compares 7-day forward TTF returns during high-SDI scarcity
observations against low-SDI surplus observations. This checks whether shortages matter
more than surpluses, which is economically plausible because surplus gas can be stored,
while a shortage cannot be created instantly.

### 5. Scarcity-Risk Analysis

The project also asks whether storage tightness identifies fragile future market states
better than it predicts simple price direction. It builds three no-lookahead features:

- `scarcity_z`: historical-only storage scarcity Z-score, positive when storage is low.
- `scarcity_z_change_7d`: one-week change in scarcity pressure.
- `withdrawal_pressure_7d`: unusual one-week storage draw versus historical seasonal behaviour.

These are tested against two forward-looking targets built only from t+1 through t+7:

- Next-week realised TTF volatility.
- Probability of a large absolute next-week TTF move.

In the current real-only run, the headline next-week volatility and large-move tests are
positive but weak after FDR correction. The robustness table is more informative:
high `scarcity_z` days show higher next-week realised volatility pre-crisis, during the
crisis, and when the crisis period is excluded. The post-crisis window is significantly
negative, which is reported directly rather than hidden; it suggests the scarcity-vol
relationship changed after the crisis normalisation. This is market-fragility evidence,
not a finished volatility trading model.

### 6. Walk-Forward Backtest

The strategy is deliberately simple:

```text
Train on all prior years -> test on the next year
Entry: abs(composite) > 1.50 standard deviations
Direction: long TTF if composite is positive, short TTF if negative
Exit: fixed 7-day holding period
Costs: 0.1% transaction cost per trade
Sizing: volatility-scaled and capped
```

The backtest is used as a sanity check on the research signal. It is not presented as a
production trading model.

### 7. Clean Spark Spread

The clean spark spread links gas, power, and carbon markets:

```text
CSS = German Power Price - 2.0 * TTF Gas Price - 0.202 * EUA Carbon Price
```

Positive CSS means gas-fired generation is economically in merit. Negative CSS means gas
plants are less profitable, reducing power-sector gas demand.

The current real-only CSS sample starts on 2021-10-18 because that is when the available
Yahoo EUA carbon series begins. The project deliberately leaves earlier carbon values
missing instead of using synthetic pre-crisis carbon assumptions.

---

## Quick Start

### 1. Create an Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run the Full Research Pipeline

```bash
python run_analysis.py
```

### 3. Run the Dashboard

```bash
streamlit run dashboard.py
```

Then open the local Streamlit URL shown in your terminal.

The dashboard loads precomputed artifacts from `outputs/`. Running `python run_analysis.py`
or `make analysis` refreshes those artifacts.

### 4. Run the Test Suite

```bash
python -m pytest tests/ -v
```

If you prefer Make commands:

```bash
make run
make analysis
make analysis-real
make dashboard
make test
```

`make run` installs dependencies, runs the tests, runs the full analysis, and then
launches the Streamlit dashboard.

---

## Optional Live Data Setup

The project runs immediately using the saved output snapshot. To refresh with your own
live credentials, copy the example environment file:

```bash
cp .env.example .env
```

Then edit `.env`:

```bash
GIE_API_KEY=your_gie_key
ENTSOE_API_KEY=your_entsoe_key
ALLOW_SYNTHETIC_FALLBACK=false
```

Useful free registrations:

- GIE AGSI+/ALSI: https://agsi.gie.eu
- ENTSO-E Transparency Platform: https://transparency.entsoe.eu

After adding keys:

```bash
python run_analysis.py --refresh --real-only
```

If a source is unavailable, the pipeline marks the data status and falls back rather than
silently failing in demo mode. In real-only mode, the run stops instead of using
synthetic fallback data. This is the recommended mode for final research outputs.

---

## Dashboard

The Streamlit dashboard has six sections:

| Tab | Purpose |
| --- | --- |
| Live Signals | Current composite and component signals with recent history |
| Backtest | Walk-forward P&L, drawdown, rolling Sharpe, annual and regime breakdown |
| Analysis | Granger heatmap, non-linearity test, and available cross-market checks |
| Storage | Storage fill, historical seasonal baseline, and regime distribution |
| Spark Spread | Gas-power-carbon economics and crisis-period decomposition |
| Methodology | Plain-English explanation of the research design |

---

## Testing and CI

The test suite covers:

- Synthetic data realism and crisis-period behaviour.
- Signal construction, sign conventions, and regime classification.
- Granger and non-linearity analysis outputs.
- FDR-adjusted Granger significance.
- ADF/KPSS stationarity diagnostics for Granger input series.
- Storage-dominance disclosure for the weighted composite.
- Scarcity-risk target construction using future windows only.
- No-lookahead scarcity, storage momentum, withdrawal-pressure, and HDD features.
- Pre-specified 7-day forward-return horizon correctness.
- ENTSO-E renewable actual-generation endpoint usage.
- Observed-vs-forward-filled commodity market-day flags.
- No-lookahead storage baseline construction.
- Precomputed dashboard output loading.
- Walk-forward backtest mechanics and open-position tracking.
- Data integrity checks.

GitHub Actions runs the test suite on push and pull request via `.github/workflows/ci.yml`.
The optional daily update workflow can refresh the cached data when repository secrets are
configured.

---

## Limitations

- Granger causality is predictive evidence, not proof of structural causation.
- The current composite result is not FDR-significant at the 5% level after correcting
  across tested signal/lag combinations.
- The composite is intentionally storage-dominated. That makes the economic story clear,
  but it should not be described as an equal-weight multi-factor model.
- Stationarity diagnostics are mixed for the storage-led composite and SDI: KPSS is
  acceptable, but ADF is borderline. This is another reason to frame Granger output as
  exploratory market intelligence rather than causal proof.
- The backtest is intentionally simple. Its Sharpe is respectable in the current run,
  but the annualised return is small, so it should be treated as a validation exercise
  rather than a deployable trading strategy.
- Scarcity-risk analysis is a research diagnostic, not a deployable volatility trading
  model.
- The saved cache is useful for reproducibility, but live data refreshes depend on
  third-party API availability and credentials.
- The free Yahoo commodity tickers may not provide perfect historical coverage; strict
  real-only refreshes avoid calibrated synthetic price fills. Observed market-day
  coverage is reported separately from short weekend/holiday forward-fill.
- Cross-country analysis requires ENTSO-E credentials for a fresh refresh. The saved
  output snapshot includes DE/FR/NL/BE/IT power markets.
- This is a research and education project, not financial advice.

---

## CV-Ready Summary

```text
European Energy Signal System | Python, pandas, statsmodels, Streamlit

Built a reproducible commodity-market research platform testing whether physical
European gas-market fundamentals lead TTF futures returns. Engineered data pipelines
for GIE storage/LNG, ENTSO-E power, SMARD renewables, Open-Meteo weather, and Yahoo
TTF/EUA data; constructed no-lookahead seasonal signals; ran FDR-corrected Granger,
ADF/KPSS stationarity diagnostics, regime, non-linearity, scarcity-risk, spark-spread,
and walk-forward backtest analysis.
Current real-only run finds no robust standalone directional alpha, but shows
statistically significant asymmetric scarcity price impact, cross-country power-market
transmission across DE/FR/NL/BE/IT, and stronger volatility behaviour in scarcity
robustness tests. The project explicitly discloses that the composite is storage-led
rather than equal-factor, and frames physical fundamentals as market-intelligence and
market-fragility indicators rather than an overfit trading strategy.
```

---

## License

MIT License. See `LICENSE` for details.
