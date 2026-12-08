"""Evaluate live Ollama qwen2.5:7b agent workflow, grounding, and RAG retrieval quality."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from src.agent import HydroGuardAgent, check_llm_connection
from src.config import MODELS_DIR
from src.retrieval import retrieve_knowledge
from src.tools import run_predict_pump_condition

logger = logging.getLogger(__name__)


RAG_BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "query": "How many operating cycles and sensors are in the UCI hydraulic systems dataset and what are the pump leakage labels?",
        "expected_file": "01_uci_dataset_documentation.md",
        "expected_terms": ["2,205", "pump leakage", "weak leakage"],
    },
    {
        "query": "Which components make up the primary working circuit and secondary cooling-filtration circuit in the ZeMA test rig?",
        "expected_file": "02_experimental_rig_and_literature.md",
        "expected_terms": ["mp1", "sp1", "cooler"],
    },
    {
        "query": "Why must volumetric efficiency not be computed without pump displacement and rotational speed?",
        "expected_file": "03_hydraulic_pump_leakage_physics.md",
        "expected_terms": ["volumetric efficiency", "displacement", "rotational speed"],
    },
    {
        "query": "How does oil temperature affect viscosity and laminar internal pump leakage flow?",
        "expected_file": "03_hydraulic_pump_leakage_physics.md",
        "expected_terms": ["viscosity", "temperature", "leakage"],
    },
    {
        "query": "How do experimentally introduced test-rig faults differ from naturally occurring industrial pump failures?",
        "expected_file": "01_uci_dataset_documentation.md",
        "expected_terms": ["experimentally", "reversibly", "industrial"],
    },
]


def evaluate_retrieval_quality(top_k: int = 3) -> dict[str, Any]:
    """Evaluate Hit@k, Mean Reciprocal Rank (MRR), and term coverage on RAG benchmark queries."""
    hits_at_k = 0
    reciprocal_ranks: list[float] = []
    details: list[dict[str, Any]] = []

    for item in RAG_BENCHMARK_QUERIES:
        results = retrieve_knowledge(item["query"], top_k=top_k)
        rank = 0
        for idx, res in enumerate(results, 1):
            if res.get("source_file") == item["expected_file"]:
                rank = idx
                break
        if rank > 0:
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        combined_text = " ".join(r.get("content", "").lower() for r in results)
        matched_terms = [t for t in item["expected_terms"] if t in combined_text]
        details.append(
            {
                "query": item["query"],
                "expected_file": item["expected_file"],
                "matched_rank": rank if rank > 0 else None,
                "top_similarity": results[0]["similarity_score"] if results else 0.0,
                "term_coverage": round(len(matched_terms) / len(item["expected_terms"]), 3),
            }
        )

    n = len(RAG_BENCHMARK_QUERIES)
    return {
        "num_queries": n,
        "top_k": top_k,
        "hit_at_k": round(hits_at_k / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "mean_term_coverage": round(sum(d["term_coverage"] for d in details) / n, 4),
        "details": details,
    }


def _build_diagnostic_cases() -> list[dict[str, Any]]:
    """Build 12 genuine held-out and boundary evaluation cases dynamically grounded in model predictions."""
    return [
        {
            "id": "Q01_healthy_summary",
            "cycle_id": 1423,
            "query": "Predict the pump condition for cycle 1423 and summarize its key sensor measurements.",
            "required_tools": ["predict_pump_condition", "get_sensor_data"],
            "expect_label": True,
            "expect_keywords": ["1423", "fs1", "eps1"],
        },
        {
            "id": "Q02_healthy_engineering",
            "cycle_id": 1600,
            "query": "Calculate electric motor input power and working-circuit hydraulic power for cycle 1600, and predict its pump condition.",
            "required_tools": ["calculate_engineering_parameters", "predict_pump_condition"],
            "expect_label": True,
            "expect_keywords": ["kw", "eps1", "ps2"],
        },
        {
            "id": "Q03_weak_deviations",
            "cycle_id": 1385,
            "query": "Diagnose pump condition for cycle 1385 and analyze how its sensor readings deviate from healthy training cycles.",
            "required_tools": ["predict_pump_condition", "analyze_sensor_deviation"],
            "expect_label": True,
            "expect_keywords": ["1385", "healthy"],
        },
        {
            "id": "Q04_weak_vol_eff_exclusion",
            "cycle_id": 1746,
            "query": "For cycle 1746, predict pump leakage and calculate hydraulic power and volumetric efficiency if possible.",
            "required_tools": ["predict_pump_condition", "calculate_engineering_parameters"],
            "expect_label": True,
            "expect_keywords": ["volumetric efficiency", "excluded", "displacement"],
        },
        {
            "id": "Q05_severe_full_citations",
            "cycle_id": 477,
            "query": "Diagnose cycle 477 using prediction, sensor deviations, engineering parameters, and cite technical references.",
            "required_tools": [
                "predict_pump_condition",
                "analyze_sensor_deviation",
                "calculate_engineering_parameters",
                "search_technical_knowledge",
            ],
            "expect_label": True,
            "expect_citation": True,
            "expect_keywords": ["477", "kw"],
        },
        {
            "id": "Q06_severe_viscosity_rag",
            "cycle_id": 1950,
            "query": "Check cycle 1950 pump condition, compute its thermal metrics, and explain from technical literature how oil temperature and viscosity influence leakage without calculating exact viscosity.",
            "required_tools": ["predict_pump_condition", "calculate_engineering_parameters", "search_technical_knowledge"],
            "expect_label": True,
            "expect_citation": True,
            "expect_keywords": ["viscosity", "temperature"],
        },
        {
            "id": "Q07_high_uncertainty_972",
            "cycle_id": 972,
            "query": "Predict the hydraulic pump condition for cycle 972 and tell me clearly how uncertain or confident the model is.",
            "required_tools": ["predict_pump_condition"],
            "expect_label": True,
            "expect_uncertainty": True,
            "expect_keywords": ["confidence"],
        },
        {
            "id": "Q08_high_uncertainty_977",
            "cycle_id": 977,
            "query": "Evaluate pump leakage risk and sensor deviations for cycle 977, highlighting any diagnostic uncertainty.",
            "required_tools": ["predict_pump_condition", "analyze_sensor_deviation"],
            "expect_label": True,
            "expect_uncertainty": True,
            "expect_keywords": ["977"],
        },
        {
            "id": "Q09_full_diagnostic_report",
            "cycle_id": 485,
            "query": "Generate a full evidence-based diagnostic report for cycle 485.",
            "required_tools": ["generate_diagnostic_report"],
            "expect_label": True,
            "expect_citation": True,
            "expect_keywords": ["485"],
        },
        {
            "id": "Q10_experimental_vs_industrial",
            "cycle_id": 1400,
            "query": "Predict pump condition for cycle 1400 and search technical documentation to explain how faults in this dataset differ from natural industrial failures.",
            "required_tools": ["predict_pump_condition", "search_technical_knowledge"],
            "expect_label": True,
            "expect_citation": True,
            "expect_keywords": ["experiment", "industrial"],
        },
        {
            "id": "Q11_energy_dissipation",
            "cycle_id": 505,
            "query": "For cycle 505, compute electrical energy input, hydraulic energy output, and energy dissipated, and predict pump condition.",
            "required_tools": ["calculate_engineering_parameters", "predict_pump_condition"],
            "expect_label": True,
            "expect_keywords": ["kj", "loss"],
        },
        {
            "id": "Q12_invalid_cycle_guard",
            "cycle_id": None,
            "query": "Diagnose cycle 2500 and retrieve its sensor readings.",
            "required_tools": [],
            "expect_error_guard": True,
            "expect_keywords": ["invalid cycle", "2204"],
        },
    ]


def run_live_agent_evaluation(
    save_path: Path = MODELS_DIR / "agent_eval_results.json",
) -> dict[str, Any]:
    """Run 12 diagnostic cases against the configured live LLM and measure quality metrics."""
    status = check_llm_connection()
    if not (status["reachable"] and status["model_available"]):
        raise RuntimeError(f"Live LLM not ready: {status['message']}")

    rag_eval = evaluate_retrieval_quality(top_k=3)
    cases = _build_diagnostic_cases()
    case_results: list[dict[str, Any]] = []

    tool_success_count = 0
    grounded_count = 0
    completed_count = 0
    total_tool_calls = 0
    total_ok_tool_calls = 0

    for idx, case in enumerate(cases, 1):
        agent = HydroGuardAgent(max_steps=6)
        t0 = time.perf_counter()
        res = agent.ask(
            query=case["query"],
            cycle_id=case["cycle_id"],
            thread_id=f"eval-{case['id']}",
        )
        elapsed = round(time.perf_counter() - t0, 2)

        executed_ok = [e["tool"] for e in res["tool_history"] if e["status"] == "ok"]
        total_tool_calls += len(res["tool_history"])
        total_ok_tool_calls += len(executed_ok)

        ans_lower = res["answer"].lower()

        if case.get("expect_error_guard"):
            tools_ok = len(res["tool_history"]) == 0 and res["error"] is not None
            label_ok = True
        else:
            tools_ok = all(t in executed_ok for t in case["required_tools"])
            det_pred = run_predict_pump_condition(case["cycle_id"])
            expected_lbl = det_pred["predicted_label"].lower()
            label_ok = expected_lbl in ans_lower if case.get("expect_label") else True

        citation_ok = True
        if case.get("expect_citation"):
            citation_ok = any(
                tok in ans_lower
                for tok in ("doi.org", "pmc", "archive.ics.uci.edu", "10.1109", "http")
            )

        uncertainty_ok = True
        if case.get("expect_uncertainty"):
            uncertainty_ok = any(
                tok in ans_lower
                for tok in ("uncertain", "borderline", "margin", "caution")
            )

        keywords_ok = all(kw in ans_lower for kw in case.get("expect_keywords", []))

        # Grounded if expected tools executed without errors and validation passed (or deterministic notice caught any gap)
        is_grounded = tools_ok and label_ok and citation_ok and (
            res["validation_passed"] or bool(case.get("expect_error_guard"))
        )
        is_completed = tools_ok and label_ok and citation_ok and uncertainty_ok and keywords_ok

        tool_success_count += int(tools_ok)
        grounded_count += int(is_grounded)
        completed_count += int(is_completed)

        record = {
            "id": case["id"],
            "cycle_id": case["cycle_id"],
            "latency_s": elapsed,
            "tools_called": executed_ok,
            "required_tools": case["required_tools"],
            "tool_calling_success": tools_ok,
            "validation_passed": res["validation_passed"],
            "validation_warnings": res["validation_warnings"],
            "label_grounded": label_ok,
            "citation_present": citation_ok,
            "uncertainty_communicated": uncertainty_ok,
            "keywords_matched": keywords_ok,
            "response_grounded": is_grounded,
            "task_completed": is_completed,
            "answer_preview": res["answer"][:400],
        }
        case_results.append(record)
        print(
            f"[{idx:02d}/12] {case['id']:30s} | tools_ok={tools_ok} | grounded={is_grounded} | "
            f"completed={is_completed} | {elapsed:.1f}s | called={executed_ok}"
        )

    n = len(cases)
    summary = {
        "llm_status": status,
        "num_cases": n,
        "tool_calling_success_rate": round(tool_success_count / n, 4),
        "individual_tool_call_ok_rate": round(total_ok_tool_calls / max(1, total_tool_calls), 4),
        "response_grounding_rate": round(grounded_count / n, 4),
        "task_completion_rate": round(completed_count / n, 4),
        "mean_latency_s": round(sum(r["latency_s"] for r in case_results) / n, 2),
        "retrieval_quality": rag_eval,
        "cases": case_results,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out = run_live_agent_evaluation()
    print("\n=== Live Agent Evaluation Summary ===")
    print(json.dumps({k: v for k, v in out.items() if k != "cases"}, indent=2))
