"""Smoke and live-LLM integration tests for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.agent import check_llm_connection

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_dashboard_renders_without_errors() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "HydroGuard AI" in at.title[0].value
    assert len(at.metric) >= 7
    assert len(at.dataframe) >= 4


_LIVE_STATUS = check_llm_connection()


@pytest.mark.skipif(
    not (_LIVE_STATUS["reachable"] and _LIVE_STATUS["model_available"]),
    reason=f"Live LLM unavailable: {_LIVE_STATUS['message']}",
)
def test_streamlit_dashboard_live_llm_chat_and_tool_history() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.exception
    assert any("ready" in s.value.lower() for s in at.success)

    assert len(at.chat_input) == 1
    at.chat_input[0].set_value(
        "Predict the hydraulic pump condition for the selected cycle and compute working-circuit hydraulic power."
    ).run(timeout=180)

    assert not at.exception
    assert len(at.chat_message) >= 2
    tool_history = at.session_state["tool_history"]
    assert len(tool_history) >= 1
    assert all(entry["status"] == "ok" for entry in tool_history)
