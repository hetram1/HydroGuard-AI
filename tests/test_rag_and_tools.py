"""Tests for FAISS RAG retrieval and all six LangChain diagnostic tools."""

from __future__ import annotations

import json

import pytest

from src.retrieval import retrieve_knowledge
from src.tools import (
    analyze_sensor_deviation,
    calculate_engineering_parameters,
    generate_diagnostic_report,
    get_sensor_data,
    predict_pump_condition,
    search_technical_knowledge,
)


def test_faiss_retrieval_returns_cited_relevant_chunks() -> None:
    hits = retrieve_knowledge("How does oil temperature affect pump internal leakage and viscosity?", top_k=3)
    assert len(hits) == 3
    for h in hits:
        assert h["title"]
        assert h["source_url"].startswith("http")
        assert h["citation"]
        assert 0.0 <= h["similarity_score"] <= 1.0
        assert len(h["content"]) > 30
    combined = " ".join(h["content"].lower() for h in hits)
    assert "viscosity" in combined or "leakage" in combined


def test_faiss_retrieval_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        retrieve_knowledge("   ")


@pytest.mark.parametrize("held_out_cid", [1423, 975, 477, 505])
def test_tools_on_held_out_cycles_and_no_label_leakage(held_out_cid: int) -> None:
    raw_sensor_json = get_sensor_data.invoke({"cycle_id": held_out_cid})
    sensor_data = json.loads(raw_sensor_json)
    assert sensor_data["cycle_id"] == held_out_cid
    assert len(sensor_data["sensors"]) == 17
    # Ground-truth profile fields must never be exposed
    for forbidden in ["pump_leakage", "cooler_condition", "valve_condition", "accumulator_pressure", "stable_flag"]:
        assert forbidden not in sensor_data

    pred_data = json.loads(predict_pump_condition.invoke({"cycle_id": held_out_cid}))
    assert pred_data["evaluation_split"] == "held_out_test"
    assert pred_data["predicted_label"] in {"No leakage", "Weak leakage", "Severe leakage"}
    assert sum(pred_data["confidence_scores"].values()) == pytest.approx(1.0, abs=1e-3)
    assert "ground_truth" not in pred_data

    dev_data = json.loads(analyze_sensor_deviation.invoke({"cycle_id": held_out_cid}))
    assert dev_data["healthy_reference_cycle_count"] > 0
    assert len(dev_data["deviations"]) >= 8

    eng_data = json.loads(calculate_engineering_parameters.invoke({"cycle_id": held_out_cid}))
    assert "working_circuit_hydraulic_power" in eng_data["calculated_parameters"]
    assert len(eng_data["excluded_calculations"]) == 4


def test_high_uncertainty_held_out_cycle_972_flagged() -> None:
    pred = json.loads(predict_pump_condition.invoke({"cycle_id": 972}))
    assert pred["evaluation_split"] == "held_out_test"
    assert pred["uncertainty_level"] == "high"
    assert pred["top2_margin"] < 0.15


def test_search_tool_and_full_report_generation_on_held_out_cycle() -> None:
    rag_res = json.loads(search_technical_knowledge.invoke({"query": "volumetric efficiency theoretical flow", "top_k": 2}))
    assert rag_res["num_results"] == 2

    rep = json.loads(generate_diagnostic_report.invoke({"cycle_id": 477, "diagnostic_notes": "Held-out check."}))
    md = rep["report_markdown"]
    assert "HydroGuard AI Diagnostic Report" in md
    assert "Excluded Calculations" in md
    assert "Verified Scientific & Technical References" in md
    assert "Held-out check." in md
    assert len(rep["references"]) >= 1
