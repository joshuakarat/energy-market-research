"""Compatibility entry point for ``python run_analysis.py``."""

import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

main = import_module("energy_market.cli").main


if __name__ == "__main__":
    main()
