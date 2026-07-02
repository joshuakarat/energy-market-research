.PHONY: install test analysis analysis-real dashboard run clean

MPLCONFIGDIR ?= /tmp/matplotlib-cache

install:
	python3 -m pip install --upgrade pip
	python3 -m pip install -r requirements.txt

test:
	PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$(MPLCONFIGDIR) python3 -m pytest tests/ -v -p no:cacheprovider

analysis:
	PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$(MPLCONFIGDIR) python3 run_analysis.py

analysis-real:
	PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$(MPLCONFIGDIR) python3 run_analysis.py --refresh --real-only

dashboard:
	MPLCONFIGDIR=$(MPLCONFIGDIR) streamlit run dashboard.py

run: install test analysis dashboard

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	find . -name ".DS_Store" -type f -delete
	find . -name ".pytest_cache" -type d -prune -exec rm -rf {} +
