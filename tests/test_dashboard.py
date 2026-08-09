from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_saved_dashboard_renders_without_exception() -> None:
    dashboard = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(str(dashboard), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "European Gas Market Research"
    assert [tab.label for tab in app.tabs] == [
        "Research design",
        "Forecast evidence",
        "Strategy audit",
        "Data & reproducibility",
    ]
