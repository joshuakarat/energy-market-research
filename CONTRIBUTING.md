# Contributing

Changes that affect a headline number must update tests, regenerate `outputs/`, and
explain the information-set impact. Do not add a feature without documenting its unit,
observation timestamp, publication timestamp, availability lag, revision policy, and
economic mechanism in `data/source_catalog.json`.

```bash
uv sync --all-extras --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=energy_market --cov-report=term-missing
uv run energy-research
git diff -- outputs/
```

Research changes should answer:

1. Was the hypothesis specified before viewing its test slice?
2. Does any target overlap a training, validation, or preprocessing window?
3. Are all transforms fitted inside the training window or strictly causal?
4. Does inference account for overlapping targets and serial dependence?
5. Is the result stable to economically sensible costs and adjacent parameters?
6. Is a null or adverse latest-period result displayed as prominently as a positive one?

