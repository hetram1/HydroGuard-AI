"""Single-agent LangGraph workflow for physics-guided hydraulic pump fault diagnosis."""

from __future__ import annotations

import json
import logging
import re
from typing import Annotated, Any, Literal, Sequence, TypedDict

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.config import (
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    NUM_CYCLES,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)
from src.tools import ALL_TOOLS

logger = logging.getLogger(__name__)

TOOL_MAP = {tool_obj.name: tool_obj for tool_obj in ALL_TOOLS}

SYSTEM_PROMPT = """You are HydroGuard AI, an engineering diagnostic assistant for industrial hydraulic pump internal leakage using the UCI Condition Monitoring of Hydraulic Systems dataset (2,205 cycles, indices 0 to 2204).

Strict scientific and epistemic rules:
1. NEVER invent, guess, or extrapolate sensor measurements, ML predictions, engineering calculations, or citations. Always call the available tools to obtain verified values.
2. NEVER perform arithmetic estimates in free text when `calculate_engineering_parameters` is available; rely strictly on deterministic tool outputs.
3. For a cycle diagnosis, call the relevant tools (`get_sensor_data`, `predict_pump_condition`, `analyze_sensor_deviation`, `calculate_engineering_parameters`, and `search_technical_knowledge` or `generate_diagnostic_report` as appropriate).
4. In your final response, ALWAYS include the exact results from EVERY tool you invoked:
   - State the predicted condition (`predicted_label`), uncalibrated confidence scores, selected model name, and `uncertainty_level` whenever `predict_pump_condition` ran.
   - State key observed deviations from `analyze_sensor_deviation` if invoked.
   - State computed hydraulic/electric power, losses, and explicitly excluded calculations from `calculate_engineering_parameters` if invoked.
   - Cite exact document titles and URLs/DOIs retrieved by `search_technical_knowledge` (NEVER invent URLs).
   - NEVER claim a diagnostic report was generated unless you actually invoked `generate_diagnostic_report`.
5. Do NOT ask for or reveal ground-truth test labels; treat ML probabilities strictly as uncalibrated confidence scores, not guarantees of correctness.
6. Clearly distinguish experimentally induced bypass faults on the ZeMA test rig from naturally occurring industrial wear, and explicitly communicate uncertainty whenever `uncertainty_level` is moderate or high."""


class AgentState(TypedDict):
    """Typed state managed across the LangGraph diagnostic workflow."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    cycle_id: int | None
    tool_history: list[dict[str, Any]]
    step_count: int
    max_steps: int
    input_valid: bool
    validation_passed: bool
    validation_warnings: list[str]
    error: str | None


def check_llm_connection(
    provider: str = LLM_PROVIDER,
    model: str = LLM_MODEL,
    ollama_base_url: str = OLLAMA_BASE_URL,
) -> dict[str, Any]:
    """Check whether the configured LLM runtime is reachable without throwing."""
    if provider == "ollama":
        url = f"{ollama_base_url.rstrip('/')}/api/tags"
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                model_ready = any(m == model or m.startswith(f"{model.split(':')[0]}:") for m in models)
                return {
                    "reachable": True,
                    "provider": "ollama",
                    "configured_model": model,
                    "model_available": model_ready,
                    "installed_models": models,
                    "message": (
                        f"Ollama reachable; model '{model}' ready."
                        if model_ready
                        else f"Ollama reachable at {ollama_base_url}, but '{model}' is not pulled yet (installed: {models})."
                    ),
                }
        except Exception as exc:
            return {
                "reachable": False,
                "provider": "ollama",
                "configured_model": model,
                "model_available": False,
                "installed_models": [],
                "message": f"Ollama not reachable at {ollama_base_url}: {exc}",
            }

    if provider == "openai_compatible":
        has_key = bool(OPENAI_API_KEY)
        return {
            "reachable": has_key,
            "provider": "openai_compatible",
            "configured_model": model,
            "model_available": has_key,
            "installed_models": [],
            "message": (
                f"Configured OpenAI-compatible model '{model}'."
                if has_key
                else "OPENAI_API_KEY is not set in environment."
            ),
        }

    return {
        "reachable": False,
        "provider": provider,
        "configured_model": model,
        "model_available": False,
        "installed_models": [],
        "message": f"Unsupported LLM_PROVIDER '{provider}'.",
    }


def create_chat_model(
    provider: str = LLM_PROVIDER,
    model: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE,
    ollama_base_url: str = OLLAMA_BASE_URL,
    num_ctx: int = OLLAMA_NUM_CTX,
) -> BaseChatModel:
    """Instantiate the configured LangChain chat model supporting native tool calling."""
    if provider == "ollama":
        return ChatOllama(
            model=model,
            base_url=ollama_base_url,
            temperature=temperature,
            num_ctx=num_ctx,
        )
    if provider == "openai_compatible":
        kwargs: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "api_key": OPENAI_API_KEY or "not-set",
        }
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        return ChatOpenAI(**kwargs)
    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Use 'ollama' or 'openai_compatible'.")


def _extract_cycle_id_from_text(text: str) -> int | None:
    """Extract an explicitly referenced cycle_id from user text if present."""
    match = re.search(r"\bcycle(?:\s*id|\s*number|\s*#|\s*=)?\s*(-?\d+)\b", text, flags=re.I)
    if match:
        return int(match.group(1))
    return None


def build_agent_graph(
    llm: BaseChatModel | None = None,
    checkpointer: MemorySaver | None = None,
    max_steps: int = 8,
):
    """Compile the single-agent LangGraph diagnostic workflow with validation gates."""
    chat_model = llm if llm is not None else create_chat_model()
    llm_with_tools = chat_model.bind_tools(ALL_TOOLS)

    def validate_input_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        if last_human is None or not str(last_human.content).strip():
            msg = "Please enter a non-empty hydraulic diagnostic question or cycle query."
            return {
                "input_valid": False,
                "error": msg,
                "validation_passed": False,
                "validation_warnings": [msg],
                "messages": [AIMessage(content=msg)],
            }

        text = str(last_human.content)
        detected_cid = _extract_cycle_id_from_text(text)
        cid = state.get("cycle_id") if state.get("cycle_id") is not None else detected_cid

        # If user explicitly mentions a cycle number in text, validate that exact number too
        if detected_cid is not None and (detected_cid < 0 or detected_cid >= NUM_CYCLES):
            err = (
                f"Invalid cycle ID `{detected_cid}`. Valid operating cycles in the UCI Hydraulic "
                f"Systems dataset range from `0` to `{NUM_CYCLES - 1}`."
            )
            return {
                "cycle_id": detected_cid,
                "input_valid": False,
                "error": err,
                "validation_passed": False,
                "validation_warnings": [err],
                "messages": [AIMessage(content=err)],
            }

        if cid is not None and (cid < 0 or cid >= NUM_CYCLES):
            err = (
                f"Invalid cycle ID `{cid}`. Valid operating cycles in the UCI Hydraulic "
                f"Systems dataset range from `0` to `{NUM_CYCLES - 1}`."
            )
            return {
                "cycle_id": cid,
                "input_valid": False,
                "error": err,
                "validation_passed": False,
                "validation_warnings": [err],
                "messages": [AIMessage(content=err)],
            }

        return {
            "cycle_id": cid,
            "input_valid": True,
            "error": None,
            "step_count": 0,
            "max_steps": state.get("max_steps") or max_steps,
            "tool_history": [],
            "validation_passed": False,
            "validation_warnings": [],
        }

    def agent_node(state: AgentState) -> dict[str, Any]:
        msgs: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
        if state.get("cycle_id") is not None:
            msgs.append(
                SystemMessage(
                    content=f"Active selected operating cycle context: cycle_id={state['cycle_id']}."
                )
            )
        msgs.extend(state["messages"])

        try:
            response = llm_with_tools.invoke(msgs)
            return {
                "messages": [response],
                "step_count": state.get("step_count", 0) + 1,
            }
        except Exception as exc:
            err_msg = (
                f"LLM execution failed ({type(exc).__name__}: {exc}). "
                "Verify that Ollama (`qwen2.5:7b`) or the configured LLM endpoint is running. "
                "Deterministic ML predictions, deviation analysis, and engineering calculations "
                "remain directly available in the dashboard."
            )
            logger.warning("Agent LLM invocation failed: %s", exc)
            return {
                "error": err_msg,
                "messages": [AIMessage(content=err_msg)],
            }

    def execute_tools_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []
        history = list(state.get("tool_history", []))
        tool_messages: list[ToolMessage] = []

        for call in tool_calls:
            name = call.get("name", "")
            args = call.get("args", {}) or {}
            call_id = call.get("id", name)

            if name not in TOOL_MAP:
                err_payload = json.dumps({"error": f"Unknown tool '{name}'."})
                history.append(
                    {"step": state.get("step_count", 0), "tool": name, "args": args, "status": "error", "output": err_payload}
                )
                tool_messages.append(ToolMessage(content=err_payload, tool_call_id=call_id, name=name))
                continue

            try:
                result = TOOL_MAP[name].invoke(args)
                result_str = result if isinstance(result, str) else json.dumps(result)
                history.append(
                    {"step": state.get("step_count", 0), "tool": name, "args": args, "status": "ok", "output": result_str}
                )
                tool_messages.append(ToolMessage(content=result_str, tool_call_id=call_id, name=name))
            except Exception as exc:
                err_payload = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
                history.append(
                    {"step": state.get("step_count", 0), "tool": name, "args": args, "status": "error", "output": err_payload}
                )
                tool_messages.append(ToolMessage(content=err_payload, tool_call_id=call_id, name=name))

        return {
            "messages": tool_messages,
            "tool_history": history,
        }

    def validate_response_node(state: AgentState) -> dict[str, Any]:
        """Deterministic validation gate checking tool grounding, citations, limits, and uncertainty."""
        warnings: list[str] = list(state.get("validation_warnings", []))
        history = state.get("tool_history", [])
        messages = list(state.get("messages", []))
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        answer_text = str(last_ai.content) if last_ai is not None else ""
        answer_lower = answer_text.lower()

        if state.get("error"):
            return {"validation_passed": False, "validation_warnings": warnings}

        if state.get("step_count", 0) >= state.get("max_steps", max_steps) and getattr(last_ai, "tool_calls", None):
            warnings.append("Execution step limit reached before the LLM finished tool calls.")

        cid = state.get("cycle_id")
        tools_used = {entry["tool"] for entry in history if entry.get("status") == "ok"}
        if cid is not None and not tools_used:
            warnings.append(
                f"No verified tools were executed for cycle {cid}; conclusions must not rely on unverified claims."
            )

        failed_tools = [entry["tool"] for entry in history if entry.get("status") != "ok"]
        if failed_tools:
            warnings.append(f"One or more tool calls failed: {', '.join(failed_tools)}.")

        # Verify prediction reporting and explicit uncertainty disclosure
        for entry in history:
            if entry.get("tool") == "predict_pump_condition" and entry.get("status") == "ok":
                try:
                    pred_data = json.loads(entry["output"])
                    pred_label = str(pred_data.get("predicted_label", ""))
                    u_level = pred_data.get("uncertainty_level")
                    max_conf = pred_data.get("max_confidence")
                    margin = pred_data.get("top2_margin")
                    if pred_label and pred_label.lower() not in answer_lower:
                        warnings.append(
                            f"Response omitted verified prediction '{pred_label}' "
                            f"(max confidence={max_conf}, uncertainty={u_level})."
                        )
                    if u_level in {"moderate", "high"}:
                        has_uncert_disclosure = any(
                            kw in answer_lower
                            for kw in ("uncertain", "borderline", "margin", "caution", "confidence")
                        )
                        if u_level == "high":
                            has_uncert_disclosure = any(
                                kw in answer_lower for kw in ("uncertain", "borderline", "margin", "caution")
                            )
                        if not has_uncert_disclosure:
                            warnings.append(
                                f"Model uncertainty is {u_level} (max confidence={max_conf}, margin={margin}); "
                                "interpret prediction cautiously."
                            )
                except Exception:
                    pass

        # Verify retrieved scientific references are cited when RAG search ran
        retrieved_refs: list[str] = []
        for entry in history:
            if entry.get("tool") == "search_technical_knowledge" and entry.get("status") == "ok":
                try:
                    rag_data = json.loads(entry["output"])
                    for item in rag_data.get("results", []):
                        url = item.get("source_url") or item.get("doi") or ""
                        title = item.get("title", "")
                        if url:
                            retrieved_refs.append(f"{title} ({url})")
                except Exception:
                    pass
        if retrieved_refs:
            has_citation = any(
                token in answer_lower
                for token in ("doi.org", "pmc", "archive.ics.uci.edu", "10.1109", "helwig", "yildirim", "khan", "http")
            )
            if not has_citation:
                unique_refs = list(dict.fromkeys(retrieved_refs))[:3]
                warnings.append("Retrieved scientific references were omitted; verified citations: " + "; ".join(unique_refs))

        # Guard against claiming a diagnostic report was generated when tool wasn't invoked
        if (
            "report is generated" in answer_lower or "report has been generated" in answer_lower
        ) and "generate_diagnostic_report" not in tools_used:
            warnings.append("Response mentioned report generation, but `generate_diagnostic_report` was not invoked.")

        extra_messages: list[BaseMessage] = []
        if warnings:
            notice = "\n\n---\n**Deterministic Validation Notice:**\n" + "\n".join(
                f"- {w}" for w in warnings
            )
            msg_kwargs: dict[str, Any] = {"content": (answer_text + notice).strip()}
            if last_ai is not None and getattr(last_ai, "id", None):
                msg_kwargs["id"] = last_ai.id
            extra_messages.append(AIMessage(**msg_kwargs))

        return {
            "validation_passed": len(warnings) == 0,
            "validation_warnings": warnings,
            "messages": extra_messages,
        }

    def route_after_input(state: AgentState) -> Literal["agent", "__end__"]:
        return "agent" if state.get("input_valid", False) else "__end__"

    def route_after_agent(state: AgentState) -> Literal["tools", "validate"]:
        if state.get("error"):
            return "validate"
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None)
        if tool_calls and state.get("step_count", 0) < state.get("max_steps", max_steps):
            return "tools"
        return "validate"

    graph = StateGraph(AgentState)
    graph.add_node("validate_input", validate_input_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", execute_tools_node)
    graph.add_node("validate", validate_response_node)

    graph.add_edge(START, "validate_input")
    graph.add_conditional_edges(
        "validate_input",
        route_after_input,
        {"agent": "agent", "__end__": END},
    )
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "validate": "validate"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("validate", END)

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=saver)


class HydroGuardAgent:
    """High-level wrapper for invoking the HydroGuard LangGraph diagnostic agent."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        max_steps: int = 8,
    ) -> None:
        self.checkpointer = MemorySaver()
        self.graph = build_agent_graph(llm=llm, checkpointer=self.checkpointer, max_steps=max_steps)
        self.max_steps = max_steps

    def ask(
        self,
        query: str,
        cycle_id: int | None = None,
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Run a diagnostic turn and return answer, tool execution trace, and validation status."""
        initial_state: AgentState = {
            "messages": [HumanMessage(content=query)],
            "cycle_id": cycle_id,
            "tool_history": [],
            "step_count": 0,
            "max_steps": self.max_steps,
            "input_valid": True,
            "validation_passed": False,
            "validation_warnings": [],
            "error": None,
        }
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self.graph.invoke(initial_state, config=config)

        ai_msgs = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
        answer = str(ai_msgs[-1].content) if ai_msgs else ""

        return {
            "answer": answer,
            "cycle_id": final_state.get("cycle_id"),
            "tool_history": final_state.get("tool_history", []),
            "step_count": final_state.get("step_count", 0),
            "validation_passed": final_state.get("validation_passed", False),
            "validation_warnings": final_state.get("validation_warnings", []),
            "error": final_state.get("error"),
        }
