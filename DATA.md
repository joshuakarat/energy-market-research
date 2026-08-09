# Data, timing, and provenance

The committed Parquet file is an immutable historical research snapshot, not a
claim of live market data. It ends on **31 December 2024**. The pipeline hashes
that input on every run and writes the hash, configuration, Git revision, package
versions, and every output hash to `outputs/run_manifest.json`.

For a credentialed strict refresh, run `energy-data-refresh`. The refresh fails closed
if GIE/ENTSO-E credentials are absent, a core source is empty, storage or weather
coverage falls below 90%, or fewer than 100 observed TTF sessions are returned. Market
prices are never imputed and a coverage/provenance JSON sidecar is written beside the
new Parquet file.

## Information clock

The forecast is formed on observed TTF sessions. TTF returns are recomputed from
consecutive observed closes; calendar weekends and forward-filled prices never
enter the return series. Physical observations are shifted by two calendar days
before an as-of join. This is deliberately more conservative than treating a gas
day or weather date as its publication timestamp.

The source catalog in `data/source_catalog.json` records fields, units, timing,
eligibility, links, and caveats. GIE documents that values describe the preceding
gas day and are published in evening updates. SMARD states that day-ahead renewable
forecasts are submitted at 18:00 for the following day.

## Known legacy-snapshot exclusion

The original snapshot's renewable fields are **not used**. The original adapter
mapped SMARD filter 1223 (brown coal) to onshore wind and filter 4067 (onshore wind)
to solar, then created an unshifted rolling average and called it a forecast. The
rebuild keeps those raw columns only so the historical input hash remains auditable,
marks them as contaminated in `outputs/data_audit.json`, and excludes them from all
features and claims.

The corrected strict adapter is `src/energy_market/sources/smard.py`. It uses actual
onshore wind 4067, offshore wind 1225, solar 4068; forecast onshore wind 123,
offshore wind 3791, solar 125/126; and combined renewable forecast 5097.

## Market-proxy limitations

`TTF=F` is a free vendor front-month/continuous proxy, not a contract-level futures
panel with a documented roll algorithm. It is adequate for demonstrating research
engineering and forecast validation, but not for claiming executable P&L. `CO2.L`
is a physically backed EUA exchange-traded product, not an EUA futures contract.
Neither carbon nor the contaminated renewable fields is used in the headline model.

## Licensing

The MIT license covers this repository's code. Third-party data retains its original
provider terms. Anyone redistributing or commercially using a refreshed snapshot must
review GIE, ENTSO-E, SMARD, Open-Meteo, and Yahoo terms independently. The committed
snapshot is provided for reproducibility of this research example; it is not relicensed
under MIT.
