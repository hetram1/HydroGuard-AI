"""Integration tests for LangGraph single-agent routing, tool execution, validation, and error handling."""

from __future__ import annotations

import json
from typing import Any, List, Optional

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent import HydroGuardAgent, check_llm_connection


class ScriptedToolCallingLLM(BaseChatModel):
    """Deterministic fake chat model returning scripted AIMessage responses for LangGraph tests."""

    responses: List[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-fake-tool-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedToolCallingLLM":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        msg = self.responses[idx]
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_agent_executes_multistep_tool_workflow_on_held_out_cycle() -> None:
    scripted = ScriptedToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "get_sensor_data", "args": {"cycle_id": 477}},
                    {"id": "c2", "name": "predict_pump_condition", "args": {"cycle_id": 477}},
                    {"id": "c3", "name": "analyze_sensor_deviation", "args": {"cycle_id": 477}},
                    {"id": "c4", "name": "calculate_engineering_parameters", "args": {"cycle_id": 477}},
                    {"id": "c5", "name": "search_technical_knowledge", "args": {"query": "pump internal leakage FS1 SE", "top_k": 2}},
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c6", "name": "generate_diagnostic_report", "args": {"cycle_id": 477}},
                ],
            ),
            AIMessage(
                content=(
                    "Cycle 477 is classified as Severe leakage (confidence 0.9921, low uncertainty). "
                    "Working flow FS1 and system efficiency SE dropped significantly vs. healthy baselines, "
                    "while volumetric efficiency remains excluded because pump displacement and speed are unknown. "
                    "Reference: https://doi.org/10.1109/I2MTC.2015.7151267"
                )
            ),
        ]
    )

    agent = HydroGuardAgent(llm=scripted, max_steps=8)
    result = agent.ask("Diagnose hydraulic pump condition for cycle 477 and generate a report.", thread_id="t-477")

    assert result["cycle_id"] == 477
    assert result["error"] is None
    assert result["validation_passed"] is True
    assert result["validation_warnings"] == []
    executed_tools = [entry["tool"] for entry in result["tool_history"]]
    assert executed_tools == [
        "get_sensor_data",
        "predict_pump_condition",
        "analyze_sensor_deviation",
        "calculate_engineering_parameters",
        "search_technical_knowledge",
        "generate_diagnostic_report",
    ]
    assert all(entry["status"] == "ok" for entry in result["tool_history"])
    assert "Severe leakage" in result["answer"]


@pytest.mark.parametrize("bad_query", ["Diagnose cycle 2500", "Check cycle -5", "   "])
def test_agent_rejects_invalid_cycle_or_empty_input(bad_query: str) -> None:
    scripted = ScriptedToolCallingLLM(responses=[AIMessage(content="Should never be called.")])
    agent = HydroGuardAgent(llm=scripted)
    result = agent.ask(bad_query, thread_id="t-bad")
    assert result["error"] is not None
    assert result["tool_history"] == []
    assert scripted.call_index == 0


def test_agent_handles_tool_errors_and_unknown_tools_gracefully() -> None:
    scripted = ScriptedToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "e1", "name": "nonexistent_tool", "args": {"x": 1}},
                    {"id": "e2", "name": "get_sensor_data", "args": {"cycle_id": 9999}},
                ],
            ),
            AIMessage(content="Unable to retrieve sensor data because cycle 9999 is invalid."),
        ]
    )
    agent = HydroGuardAgent(llm=scripted)
    result = agent.ask("Check cycle", thread_id="t-err")
    assert len(result["tool_history"]) == 2
    assert all(entry["status"] == "error" for entry in result["tool_history"])
    assert result["validation_passed"] is False
    assert any("failed" in w.lower() for w in result["validation_warnings"])


def test_agent_enforces_execution_step_limit() -> None:
    looping_msg = AIMessage(
        content="",
        tool_calls=[{"id": "loop", "name": "get_sensor_data", "args": {"cycle_id": 1423}}],
    )
    scripted = ScriptedToolCallingLLM(responses=[looping_msg, looping_msg, looping_msg])
    agent = HydroGuardAgent(llm=scripted, max_steps=1)
    result = agent.ask("Check cycle 1423", thread_id="t-limit")
    assert result["step_count"] == 1
    assert any("step limit" in w.lower() for w in result["validation_warnings"])


def test_agent_validation_appends_uncertainty_warning_when_omitted() -> None:
    # Cycle 972 is a genuine held-out cycle with high model uncertainty (margin=0.0027)
    scripted = ScriptedToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "u1", "name": "predict_pump_condition", "args": {"cycle_id": 972}}],
            ),
            # Deliberately include label without mentioning uncertainty/borderline/margin to test validation gate
            AIMessage(content="Pump condition for cycle 972 is Weak leakage (score 0.5013)."),
        ]
    )
    agent = HydroGuardAgent(llm=scripted)
    result = agent.ask("Predict cycle 972", thread_id="t-uncert")
    assert result["validation_passed"] is False
    assert any("uncertainty" in w.lower() for w in result["validation_warnings"])
    assert "Deterministic Validation Notice" in result["answer"]


def test_agent_validation_flags_missing_prediction_and_citations() -> None:
    scripted = ScriptedToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "p1", "name": "predict_pump_condition", "args": {"cycle_id": 477}},
                    {"id": "p2", "name": "search_technical_knowledge", "args": {"query": "pump internal leakage", "top_k": 2}},
                ],
            ),
            # Deliberately omit predicted label and retrieved URLs + make phantom report claim
            AIMessage(content="Power losses were elevated. A diagnostic report has been generated."),
        ]
    )
    agent = HydroGuardAgent(llm=scripted)
    result = agent.ask("Diagnose cycle 477", thread_id="t-ground")
    assert result["validation_passed"] is False
    joined = " ".join(result["validation_warnings"]).lower()
    assert "omitted verified prediction" in joined
    assert "references were omitted" in joined
    assert "generate_diagnostic_report" in joined


def test_agent_flags_ungrounded_response_when_no_tools_called() -> None:
    scripted = ScriptedToolCallingLLM(
        responses=[AIMessage(content="Cycle 477 looks fine with 7 L/min flow.")]
    )
    agent = HydroGuardAgent(llm=scripted)
    result = agent.ask("Diagnose cycle 477", thread_id="t-ungrounded")
    assert result["validation_passed"] is False
    assert any("no verified tools" in w.lower() for w in result["validation_warnings"])


def test_agent_preserves_conversation_context_across_turns() -> None:
    scripted = ScriptedToolCallingLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "m1", "name": "predict_pump_condition", "args": {"cycle_id": 1423}}],
            ),
            AIMessage(content="Cycle 1423 shows No leakage with high confidence (1.0)."),
            AIMessage(
                content="",
                tool_calls=[{"id": "m2", "name": "calculate_engineering_parameters", "args": {"cycle_id": 1423}}],
            ),
            AIMessage(content="Working hydraulic power is calculated deterministically; volumetric efficiency is excluded."),
        ]
    )
    agent = HydroGuardAgent(llm=scripted)
    r1 = agent.ask("Predict cycle 1423", thread_id="t-mem")
    r2 = agent.ask("Now calculate engineering parameters for it.", thread_id="t-mem")
    assert r1["validation_passed"] is True
    assert r2["validation_passed"] is True
    state_msgs = agent.graph.get_state({"configurable": {"thread_id": "t-mem"}}).values["messages"]
    assert len(state_msgs) >= 6


_LIVE_STATUS = check_llm_connection()


@pytest.mark.skipif(
    not (_LIVE_STATUS["reachable"] and _LIVE_STATUS["model_available"]),
    reason=f"Live LLM unavailable: {_LIVE_STATUS['message']}",
)
def test_live_llm_tool_calling_end_to_end() -> None:
    agent = HydroGuardAgent(max_steps=6)
    res = agent.ask(
        "Predict the hydraulic pump condition for cycle 477 and calculate its working-circuit hydraulic power.",
        cycle_id=477,
        thread_id="t-live",
    )
    assert res["error"] is None
    tools_called = {entry["tool"] for entry in res["tool_history"] if entry["status"] == "ok"}
    assert "predict_pump_condition" in tools_called
    assert "calculate_engineering_parameters" in tools_called
