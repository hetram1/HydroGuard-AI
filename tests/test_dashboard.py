"""Smoke tests for the Streamlit dashboard using real dataset and model artifacts."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_streamlit_dashboard_renders_without_errors() -> None:
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "HydroGuard AI" in at.title[0].value
    assert len(at.metric) >= 7
    assert len(at.dataframe) >= 4
