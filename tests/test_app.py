"""Streamlit UI integration tests for Global Health EDA dashboard."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_generator import generate_global_health_data
from src.guardrails import resolve_safe_path

APP_PATH = str(ROOT_DIR / "app.py")


@pytest.fixture(scope="session", autouse=True)
def _ensure_dataset():
    """Ensure synthetic CSV exists so AppTest passes on a fresh clone."""
    csv_path = resolve_safe_path("data/global_health_data.csv")
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        generate_global_health_data().to_csv(csv_path, index=False)


def test_app_tabs_and_downloads():
    """Test initial render, all 5 tabs, interactive radios, and download buttons."""
    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception
    assert "Global Health Econometric Dashboard" in at.title[0].value
    assert len(at.tabs) == 5
    assert len(at.download_button) >= 2

    # Switch correlation method to Spearman and residual diagnostics to Preston Curve
    for radio in at.radio:
        if "Spearman (Rank)" in radio.options:
            radio.set_value("Spearman (Rank)").run()
            assert not at.exception
        elif "Preston Curve OLS" in radio.options:
            radio.set_value("Preston Curve OLS").run()
            assert not at.exception


def test_region_filter_guardrail():
    """Test that clearing all regions triggers the guardrail warning instead of crashing."""
    at = AppTest.from_file(APP_PATH).run()
    at.sidebar.multiselect[0].set_value([]).run()
    assert not at.exception
    assert len(at.warning) > 0
