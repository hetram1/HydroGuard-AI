"""Structured LangChain tools for hydraulic pump fault diagnosis."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PUMP_LEAKAGE_LABELS,
    RAG_TOP_K,
    RAW_DATA_DIR,
    SENSOR_MAP,
    SENSOR_NAMES,
)
from src.engineering import analyze_cycle_engineering
from src.preprocessing import (
    FEATURE_COLUMNS,
    get_cycle_feature_row,
    load_processed_dataset,
    validate_cycle_id,
)
from src.retrieval import retrieve_knowledge
from src.train import KEY_BASELINE_FEATURES, classify_temperature_band

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_model_bundle(models_dir_str: str) -> tuple[Any, dict[str, Any]]:
    """Load and cache the training-CV-selected model pipeline and metadata."""
    models_dir = Path(models_dir_str)
    meta_path = models_dir / "model_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Model metadata not found in {models_dir}. Run `python -m src.train` first."
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    selected_name = metadata.get("selected_model_artifact", "pump_selected_model.joblib")
    model_path = models_dir / selected_name
    if not model_path.is_file():
        model_path = models_dir / "pump_rf_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model artifacts not found in {models_dir}. Run `python -m src.train` first."
        )
    model = joblib.load(model_path)
    return model, metadata


def clear_model_cache() -> None:
    """Clear cached model artifacts (useful in tests)."""
    _load_model_bundle.cache_clear()


# --- Core deterministic helper functions (shared by LangChain tools and Streamlit UI) ---


def run_get_sensor_data(
    cycle_id: int,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Retrieve measured sensor statistics for cycle_id without exposing any target labels."""
    cid = validate_cycle_id(cycle_id)
    row = get_cycle_feature_row(cid, processed_dir=processed_dir)

    sensors_summary: dict[str, dict[str, Any]] = {}
    for name in SENSOR_NAMES:
        spec = SENSOR_MAP[name]
        sensors_summary[name] = {
            "quantity": spec.quantity,
            "unit": spec.unit,
            "sampling_hz": spec.sampling_hz,
            "circuit": spec.circuit,
            "is_virtual": spec.is_virtual,
            "mean": round(float(row[f"{name}_mean"]), 4),
            "std": round(float(row[f"{name}_std"]), 4),
            "min": round(float(row[f"{name}_min"]), 4),
            "max": round(float(row[f"{name}_max"]), 4),
            "rms": round(float(row[f"{name}_rms"]), 4),
            "range": round(float(row[f"{name}_range"]), 4),
        }

    return {
        "cycle_id": cid,
        "cycle_duration_s": 60,
        "sensors": sensors_summary,
        "note": (
            "Measurements come directly from the recorded UCI test-rig cycle. "
            "Ground-truth labels from profile.txt are intentionally withheld."
        ),
    }


def run_predict_pump_condition(
    cycle_id: int,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run training-CV-selected ML model inference for cycle_id without reading test labels."""
    cid = validate_cycle_id(cycle_id)
    row = get_cycle_feature_row(cid, processed_dir=processed_dir)
    model, metadata = _load_model_bundle(str(Path(models_dir).resolve()))

    model_cols = metadata.get("selected_model_feature_columns", FEATURE_COLUMNS)
    features = np.array([[float(row[col]) for col in model_cols]], dtype=np.float64)
    if not np.all(np.isfinite(features)):
        raise ValueError(f"Cycle {cid} contains non-finite feature values.")

    proba = model.predict_proba(features)[0]
    pred_class = int(np.argmax(proba))
    pred_label = PUMP_LEAKAGE_LABELS[pred_class]

    sorted_probs = np.sort(proba)[::-1]
    max_conf = float(sorted_probs[0])
    margin = float(sorted_probs[0] - sorted_probs[1])

    if max_conf >= 0.75 and margin >= 0.25:
        uncertainty_level = "low"
    elif max_conf >= 0.55 and margin >= 0.15:
        uncertainty_level = "moderate"
    else:
        uncertainty_level = "high"

    test_ids = set(metadata.get("test_cycle_ids", []))
    split_membership = "held_out_test" if cid in test_ids else "training"

    selected_key = metadata.get("selected_model_key", "logreg_102")
    selected_info = metadata.get("model_comparisons", {}).get(selected_key, {})
    cv_f1 = selected_info.get("train_cv", {}).get("macro_f1_mean")
    test_metrics = metadata.get("selected_model_test_metrics", metadata.get("random_forest_test_metrics", {}))

    top_features = metadata.get("top_feature_importances", [])[:6]
    key_observed = {
        item["feature"]: round(float(row[item["feature"]]), 4)
        for item in top_features
    }

    return {
        "cycle_id": cid,
        "selected_model": metadata.get("selected_model_display_name", "Logistic Regression (All 102 Features)"),
        "selection_basis": metadata.get("selection_criterion", "Training cross-validation macro F1"),
        "evaluation_split": split_membership,
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "confidence_scores": {
            PUMP_LEAKAGE_LABELS[i]: round(float(proba[i]), 4) for i in range(3)
        },
        "max_confidence": round(max_conf, 4),
        "top2_margin": round(margin, 4),
        "uncertainty_level": uncertainty_level,
        "top_model_drivers_observed": key_observed,
        "confidence_caveat": (
            f"Confidence scores are uncalibrated model probabilities from {metadata.get('selected_model_display_name', 'selected model')} "
            f"(selected by training-CV macro F1 = {cv_f1}), not guaranteed probabilities of correctness. "
            f"Held-out blockwise test accuracy is {test_metrics.get('accuracy', 0.0):.4f} "
            f"(macro F1 {test_metrics.get('macro_f1', 0.0):.4f}, Brier {test_metrics.get('multiclass_brier_score', 0.0):.4f})."
        ),
    }


def run_analyze_sensor_deviation(
    cycle_id: int,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Compare cycle_id against healthy training cycles in a comparable oil-temperature band."""
    cid = validate_cycle_id(cycle_id)
    row = get_cycle_feature_row(cid, processed_dir=processed_dir)
    _, metadata = _load_model_bundle(str(Path(models_dir).resolve()))

    baselines = metadata["healthy_baselines_by_temp_band"]
    ts1_mean = float(row["TS1_mean"])
    temp_band = classify_temperature_band(ts1_mean)
    if temp_band not in baselines:
        temp_band = "All Healthy"

    ref = baselines[temp_band]
    n_ref = ref["_meta"]["n_cycles"]

    focus_features = [
        "FS1_mean",
        "SE_mean",
        "EPS1_mean",
        "PS1_mean",
        "PS2_mean",
        "PS3_mean",
        "TS1_mean",
        "TS2_mean",
        "VS1_rms",
        "FS1_std",
        "SE_std",
    ]

    deviations: list[dict[str, Any]] = []
    for feat in focus_features:
        if feat not in ref:
            continue
        val = float(row[feat])
        h_mean = float(ref[feat]["mean"])
        h_std = float(ref[feat]["std"])
        p10 = float(ref[feat]["p10"])
        p90 = float(ref[feat]["p90"])
        delta = val - h_mean
        pct = (delta / h_mean * 100.0) if abs(h_mean) > 1e-9 else 0.0
        z = (delta / h_std) if h_std > 1e-9 else 0.0
        outside_p10_p90 = val < p10 or val > p90
        sensor_code = feat.split("_")[0]
        deviations.append(
            {
                "feature": feat,
                "unit": SENSOR_MAP[sensor_code].unit,
                "observed_value": round(val, 4),
                "healthy_mean": round(h_mean, 4),
                "healthy_std": round(h_std, 4),
                "healthy_p10_p90": [round(p10, 4), round(p90, 4)],
                "delta": round(delta, 4),
                "percent_diff": round(pct, 2),
                "z_score": round(z, 2),
                "outside_healthy_p10_p90": bool(outside_p10_p90),
            }
        )

    deviations.sort(key=lambda d: abs(d["z_score"]), reverse=True)
    notable = [d for d in deviations if abs(d["z_score"]) >= 1.5 or d["outside_healthy_p10_p90"]]

    return {
        "cycle_id": cid,
        "comparison_baseline": f"Healthy training cycles (pump_leakage=0) in band '{temp_band}'",
        "healthy_reference_cycle_count": n_ref,
        "observed_ts1_mean_c": round(ts1_mean, 3),
        "notable_deviations_count": len(notable),
        "deviations": deviations,
    }


def run_calculate_engineering_parameters(
    cycle_id: int,
    raw_dir: Path = RAW_DATA_DIR,
) -> dict[str, Any]:
    """Execute deterministic physics-guided hydraulic and thermal calculations."""
    return analyze_cycle_engineering(cycle_id=cycle_id, raw_dir=raw_dir)


def run_search_technical_knowledge(
    query: str,
    top_k: int = RAG_TOP_K,
) -> dict[str, Any]:
    """Retrieve technical documentation and engineering references via FAISS."""
    hits = retrieve_knowledge(query=query, top_k=top_k)
    for hit in hits:
        ref_id = hit.get("source_url") or hit.get("doi") or hit.get("source_file")
        hit["citation_string"] = f"{hit['title']} — {hit['citation']} ({ref_id})"
    return {
        "query": query,
        "num_results": len(hits),
        "results": hits,
    }


def run_generate_diagnostic_report(
    cycle_id: int,
    diagnostic_notes: str = "",
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Compile an evidence-based diagnostic report strictly from verified deterministic outputs."""
    cid = validate_cycle_id(cycle_id)
    pred = run_predict_pump_condition(cid, processed_dir=processed_dir, models_dir=models_dir)
    dev = run_analyze_sensor_deviation(cid, processed_dir=processed_dir, models_dir=models_dir)
    eng = run_calculate_engineering_parameters(cid, raw_dir=raw_dir)

    rag_query = (
        f"hydraulic pump internal leakage {pred['predicted_label']} "
        "working flow FS1 efficiency SE oil temperature viscosity"
    )
    rag = run_search_technical_knowledge(rag_query, top_k=3)

    calc = eng["calculated_parameters"]
    hyd = calc["working_circuit_hydraulic_power"]
    elec = calc["electric_motor_input"]
    loss = calc["energy_conversion_and_losses"]
    therm = calc["thermal_and_cooling"]

    top_devs = dev["deviations"][:5]
    dev_lines = "\n".join(
        f"- **{d['feature']}** ({d['unit']}): observed `{d['observed_value']}` vs. "
        f"healthy `{d['healthy_mean']} +/- {d['healthy_std']}` "
        f"(delta `{d['delta']:+.3f}`, `{d['percent_diff']:+.2f}%`, z = `{d['z_score']:+.2f}`)"
        for d in top_devs
    )

    excl_lines = "\n".join(
        f"- **{item['parameter']}** ({item['status']}): {item['reason']}"
        for item in eng["excluded_calculations"]
    )

    seen_refs: dict[str, dict[str, str]] = {}
    for hit in rag["results"]:
        key = hit["title"]
        if key not in seen_refs:
            seen_refs[key] = {
                "title": hit["title"],
                "citation": hit["citation"],
                "url": hit["source_url"],
                "license": hit["license"],
            }
    ref_lines = "\n".join(
        f"- **{r['title']}** — {r['citation']} ({r['url']}; License: {r['license']})"
        for r in seen_refs.values()
    )

    uncertainty_note = ""
    if pred["uncertainty_level"] in {"moderate", "high"}:
        uncertainty_note = (
            f"\n> **Uncertainty Notice:** Model uncertainty is **{pred['uncertainty_level']}** "
            f"(max confidence `{pred['max_confidence']:.3f}`, top-2 margin `{pred['top2_margin']:.3f}`). "
            "Treat this prediction as decision support rather than a definitive fault isolation.\n"
        )

    notes_block = f"\n### Additional Engineer / Agent Notes\n{diagnostic_notes.strip()}\n" if diagnostic_notes.strip() else ""

    report_md = f"""## HydroGuard AI Diagnostic Report — Cycle `{cid}`

### 1. Pump Condition Assessment ({pred.get('selected_model', 'Trained Classifier')})
- **Predicted Condition:** `{pred['predicted_label']}` (Class `{pred['predicted_class']}`)
- **Confidence Scores (uncalibrated):** No leakage = `{pred['confidence_scores']['No leakage']:.3f}`, Weak leakage = `{pred['confidence_scores']['Weak leakage']:.3f}`, Severe leakage = `{pred['confidence_scores']['Severe leakage']:.3f}`
- **Uncertainty Level:** `{pred['uncertainty_level']}` (top-2 margin = `{pred['top2_margin']:.3f}`, dataset split = `{pred['evaluation_split']}`)
- **Selection & Calibration Caveat:** {pred['confidence_caveat']}
{uncertainty_note}
### 2. Comparison Against Healthy Training Baseline
- **Reference Regime:** {dev['comparison_baseline']} (`n = {dev['healthy_reference_cycle_count']}` healthy training cycles)
- **Top Sensor Deviations (Ranked by |z-score|):**
{dev_lines}

### 3. Deterministic Physics & Engineering Calculations
- **Electric Motor Input (`EPS1`):** Mean `{elec['mean_power_kw']:.4f} kW`, Peak `{elec['peak_power_kw']:.4f} kW`, Cycle Energy `{elec['total_energy_kj']:.2f} kJ`
- **Working-Circuit Hydraulic Power (`PS2 x FS1 / 600`):** Cycle Mean `{hyd['cycle_mean_power_ps2_kw']:.4f} kW`, Active-Phase Mean Flow `{hyd['active_phase_mean_flow_lpm']:.3f} L/min`, Active-Phase Mean Power `{hyd['active_phase_mean_hyd_power_kw']:.4f} kW`, Hydraulic Energy `{hyd['total_hydraulic_energy_kj']:.2f} kJ`
- **Energy Conversion & Losses:** Electro-Hydraulic Power Ratio `{loss['electro_hydraulic_power_ratio_pct']:.2f}%` (Dataset `SE` mean `{loss['dataset_se_mean_pct']:.2f}%`), Unaccounted Power Loss `{loss['total_power_loss_kw']:.4f} kW` (`{loss['total_energy_dissipated_kj']:.2f} kJ` dissipated per 60 s cycle)
- **Thermal & Cooling Circuit:** `TS1 = {therm['ts1_mean_c']:.2f} °C`, `TS2 = {therm['ts2_mean_c']:.2f} °C` (`TS2 - TS1 = {therm['observed_ts2_minus_ts1_c']:+.2f} °C`), Cooler Drop `TS3 - TS4 = {therm['cooler_temp_drop_ts3_minus_ts4_c']:+.2f} °C`, Cooling Power `CP = {therm['dataset_cooling_power_cp_kw']:.3f} kW`

### 4. Excluded Calculations & Physical Limitations
{excl_lines}
- **Experimental Context:** The UCI dataset contains experimentally induced, reversible bypass faults under fixed 60 s load cycles, which differ from naturally occurring progressive field wear.
{notes_block}
### 5. Verified Scientific & Technical References
{ref_lines}
"""

    return {
        "cycle_id": cid,
        "prediction": pred,
        "deviation_summary": {
            "baseline": dev["comparison_baseline"],
            "healthy_count": dev["healthy_reference_cycle_count"],
            "top_deviations": top_devs,
        },
        "engineering": eng,
        "references": list(seen_refs.values()),
        "report_markdown": report_md,
    }


# --- LangChain @tool wrappers with Pydantic schemas ---


class CycleIdInput(BaseModel):
    """Input schema requiring a valid hydraulic operating cycle index."""

    cycle_id: int = Field(..., description="Operating cycle index from 0 to 2204.")


class KnowledgeSearchInput(BaseModel):
    """Input schema for searching verified hydraulic engineering documents."""

    query: str = Field(..., min_length=3, description="Technical engineering or dataset query.")
    top_k: int = Field(default=4, ge=1, le=8, description="Number of passages to retrieve.")


class DiagnosticReportInput(BaseModel):
    """Input schema for compiling the structured evidence-based diagnostic report."""

    cycle_id: int = Field(..., description="Operating cycle index from 0 to 2204.")
    diagnostic_notes: str = Field(
        default="",
        description="Optional summary notes synthesizing verified observations.",
    )


@tool("get_sensor_data", args_schema=CycleIdInput)
def get_sensor_data(cycle_id: int) -> str:
    """Retrieve real recorded hydraulic sensor summary statistics (PS1-PS6, EPS1, FS1-FS2, TS1-TS4, VS1, CE, CP, SE) for a cycle_id (0-2204). Does not expose ground-truth labels."""
    return json.dumps(run_get_sensor_data(cycle_id))


@tool("predict_pump_condition", args_schema=CycleIdInput)
def predict_pump_condition(cycle_id: int) -> str:
    """Predict hydraulic pump internal leakage condition (No leakage / Weak leakage / Severe leakage) for cycle_id (0-2204) using the trained Random Forest classifier and return confidence scores and uncertainty level."""
    return json.dumps(run_predict_pump_condition(cycle_id))


@tool("analyze_sensor_deviation", args_schema=CycleIdInput)
def analyze_sensor_deviation(cycle_id: int) -> str:
    """Compare cycle_id (0-2204) sensor features against healthy training cycles operating in a comparable oil-temperature band (TS1), returning z-scores and percent deviations."""
    return json.dumps(run_analyze_sensor_deviation(cycle_id))


@tool("calculate_engineering_parameters", args_schema=CycleIdInput)
def calculate_engineering_parameters(cycle_id: int) -> str:
    """Perform deterministic, time-aligned fluid mechanics and thermodynamic calculations for cycle_id (0-2204), including electric input power, working-circuit hydraulic power (P = p*Q/600), energy losses, and explicitly excluded unsupported calculations."""
    return json.dumps(run_calculate_engineering_parameters(cycle_id))


@tool("search_technical_knowledge", args_schema=KnowledgeSearchInput)
def search_technical_knowledge(query: str, top_k: int = 4) -> str:
    """Search the verified FAISS technical knowledge base (UCI documentation, peer-reviewed papers, and hydraulic physics principles) and return passages with source URLs and citations."""
    return json.dumps(run_search_technical_knowledge(query=query, top_k=top_k))


@tool("generate_diagnostic_report", args_schema=DiagnosticReportInput)
def generate_diagnostic_report(cycle_id: int, diagnostic_notes: str = "") -> str:
    """Generate a structured, evidence-based Markdown and JSON diagnostic report for cycle_id (0-2204) from verified ML, deviation, engineering, and RAG outputs."""
    return json.dumps(run_generate_diagnostic_report(cycle_id=cycle_id, diagnostic_notes=diagnostic_notes))


ALL_TOOLS = [
    get_sensor_data,
    predict_pump_condition,
    analyze_sensor_deviation,
    calculate_engineering_parameters,
    search_technical_knowledge,
    generate_diagnostic_report,
]
