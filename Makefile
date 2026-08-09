.PHONY: install install-dev quality test analysis dashboard clean

PYTHON ?= python3
PYTHONPATH := src

install:
	$(PYTHON) -m pip install -e ".[data,dashboard]"

install-dev:
	$(PYTHON) -m pip install -e ".[data,dashboard,dev]"

quality:
	PYTHONPATH=$(PYTHONPATH) ruff check .
	PYTHONPATH=$(PYTHONPATH) ruff format --check .

test:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$(PYTHONPATH) pytest --cov=energy_market --cov-report=term-missing

analysis:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m energy_market.cli

dashboard:
	PYTHONPATH=$(PYTHONPATH) streamlit run dashboard.py

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	find . -name ".pytest_cache" -type d -prune -exec rm -rf {} +
	find . -name ".ruff_cache" -type d -prune -exec rm -rf {} +
