# Changelog

## 1.0.0 — Point-in-time rebuild

- Replaced calendar-day, clipped returns with exact observed-session returns.
- Added explicit physical-data availability lags and raw observation dates.
- Replaced full/current-year seasonality with prior-year-only causal baselines.
- Reframed the primary study as HAR versus HAR-X volatility forecasting.
- Added nested gap-aware selection, target purging, HAC tests, and block bootstrap.
- Replaced the weekend-capable backtest with a non-overlapping trade ledger.
- Added strategy cost/parameter sensitivity and yearly decay reporting.
- Quarantined incorrectly labelled legacy SMARD renewable columns.
- Added strict source adapters, data catalog, run/artifact hashes, locked dependencies,
  two-version CI, 93% test coverage, and an evidence-first dashboard.

