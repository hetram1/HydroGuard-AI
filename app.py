"""HydroGuard AI — Minimal Physics-Guided Diagnostic Dashboard."""

from __future__ import annotations

import json
import uuid
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import streamlit as st

from src.agent import HydroGuardAgent, check_llm_connection
from src.config import DATA_DIR, LLM_MODEL, LLM_PROVIDER, MODELS_DIR, NUM_CYCLES
from src.preprocessing import align_cycle_signals
from src.tools import (
    run_analyze_sensor_deviation,
    run_calculate_engineering_parameters,
    run_generate_diagnostic_report,
    run_get_sensor_data,
    run_predict_pump_condition,
)

st.set_page_config(
    page_title="HydroGuard AI — Pump Fault Diagnosis",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    meta_path = MODELS_DIR / "model_metadata.json"
    if not meta_path.is_file():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "tool_history" not in st.session_state:
        st.session_state.tool_history = []
    if "latest_report" not in st.session_state:
        st.session_state.latest_report = None


def _plot_cycle_signals(cycle_id: int) -> go.Figure:
    df_10hz = align_cycle_signals(
        cycle_id, sensors=["PS1", "PS2", "PS3", "EPS1", "FS1"], target_hz=10
    )
    df_1hz = align_cycle_signals(
        cycle_id, sensors=["TS1", "TS2", "TS3", "TS4", "SE"], target_hz=1
    )

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{}, {}], [{"secondary_y": True}, {}]],
        subplot_titles=(
            "Primary Pressures PS1 & PS2 (bar, 10 Hz aligned)",
            "Working Flow FS1 (L/min, 10 Hz)",
            "Motor Input Power EPS1 (W) & System Efficiency SE (%)",
            "Oil Temperatures TS1–TS4 (°C, 1 Hz)",
        ),
    )

    fig.add_trace(go.Scatter(x=df_10hz["time_s"], y=df_10hz["PS1"], name="PS1 (bar)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_10hz["time_s"], y=df_10hz["PS2"], name="PS2 (bar)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_10hz["time_s"], y=df_10hz["FS1"], name="FS1 (L/min)"), row=1, col=2)
    fig.add_trace(go.Scatter(x=df_10hz["time_s"], y=df_10hz["EPS1"], name="EPS1 (W)"), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df_1hz["time_s"], y=df_1hz["SE"], name="SE (%)"), row=2, col=1, secondary_y=True)

    for ts_col in ["TS1", "TS2", "TS3", "TS4"]:
        fig.add_trace(go.Scatter(x=df_1hz["time_s"], y=df_1hz[ts_col], name=f"{ts_col} (°C)"), row=2, col=2)

    fig.update_layout(height=420, margin=dict(l=30, r=20, t=35, b=20), legend=dict(orientation="h", y=-0.16))
    fig.update_xaxes(title_text="Time (s)")
    return fig


def main() -> None:
    _init_session_state()
    metadata = load_model_metadata()
    if not metadata:
        st.error("Model metadata not found in `models/model_metadata.json`. Run `python -m src.train` first.")
        return

    st.title("HydroGuard AI — Hydraulic Pump Fault Diagnosis")
    st.caption(
        "Physics-guided machine learning and LangGraph agent diagnostics on the UCI Condition Monitoring "
        "of Hydraulic Systems dataset (2,205 real 60 s operating cycles)."
    )

    # Sidebar: Cycle Selection & Runtime Status
    with st.sidebar:
        st.header("Cycle Selection")
        split_filter = st.radio(
            "Cycle pool",
            options=["Held-out Test Cycles (456)", "All Cycles (2,205)"],
            index=0,
        )
        test_ids = sorted(metadata.get("test_cycle_ids", []))
        if split_filter.startswith("Held-out") and test_ids:
            cycle_id = st.selectbox("Operating Cycle ID", options=test_ids, index=0)
        else:
            cycle_id = int(
                st.number_input(
                    "Operating Cycle ID (0–2204)",
                    min_value=0,
                    max_value=NUM_CYCLES - 1,
                    value=1705,
                    step=1,
                )
            )

        split_tag = "Held-out Test Set" if cycle_id in set(test_ids) else "Training Set"
        st.info(f"Selected Cycle: `{cycle_id}` ({split_tag})\n\nGround-truth labels are withheld during diagnosis.")

        st.divider()
        st.header("LLM Runtime Status")
        llm_status = check_llm_connection()
        if llm_status["reachable"] and llm_status["model_available"]:
            st.success(f"{LLM_PROVIDER}: `{LLM_MODEL}` ready")
        else:
            st.warning(
                f"LLM unavailable ({llm_status['message']}).\n\n"
                "Cycle prediction, deviation analysis, physics calculations, and deterministic report "
                "generation work without an active LLM."
            )

    tab_diag, tab_eng, tab_agent, tab_eval = st.tabs(
        [
            "Cycle Diagnosis & Sensors",
            "Engineering Calculations",
            "Agent Chat & Diagnostic Report",
            "Model Evaluation",
        ]
    )

    # --- Tab 1: Cycle Diagnosis & Sensors ---
    with tab_diag:
        pred = run_predict_pump_condition(cycle_id)
        dev = run_analyze_sensor_deviation(cycle_id)
        sensor_summary = run_get_sensor_data(cycle_id)["sensors"]

        col_pred, col_conf = st.columns([1.1, 1.3])
        with col_pred:
            st.subheader("Predicted Pump Condition")
            st.caption(f"Model: **{pred.get('selected_model', 'Selected Classifier')}** ({pred.get('selection_basis', '')})")
            m1, m2, m3 = st.columns([1.5, 1.0, 0.9])
            m1.metric("Prediction", pred["predicted_label"])
            m2.metric("Top Confidence", f"{pred['max_confidence'] * 100:.1f}%")
            m3.metric("Uncertainty", pred["uncertainty_level"].capitalize())

            if pred["uncertainty_level"] in {"moderate", "high"}:
                st.warning(
                    f"Uncertainty is **{pred['uncertainty_level']}** (top-2 margin = `{pred['top2_margin']:.3f}`). "
                    "Verify with sensor trends and engineering inspection."
                )
            st.caption(pred["confidence_caveat"])

        with col_conf:
            st.subheader("Model Confidence Scores")
            scores = pred["confidence_scores"]
            fig_conf = go.Figure(
                go.Bar(
                    x=list(scores.values()),
                    y=list(scores.keys()),
                    orientation="h",
                    text=[f"{v * 100:.1f}%" for v in scores.values()],
                    textposition="auto",
                )
            )
            fig_conf.update_layout(
                height=190,
                xaxis=dict(range=[0, 1.05], title="Model Confidence Score (Uncalibrated Probability)"),
                margin=dict(l=20, r=20, t=10, b=30),
            )
            st.plotly_chart(fig_conf, width="stretch")

        st.subheader(f"Measured Sensor Waveforms — Cycle {cycle_id}")
        st.plotly_chart(_plot_cycle_signals(cycle_id), width="stretch")

        st.subheader("Comparison with Healthy Operating Conditions")
        st.caption(
            f"Baseline: **{dev['comparison_baseline']}** "
            f"(`n = {dev['healthy_reference_cycle_count']}` healthy training cycles; observed `TS1_mean = {dev['observed_ts1_mean_c']} °C`)."
        )
        dev_df = pd.DataFrame(dev["deviations"])
        dev_df = dev_df.rename(
            columns={
                "feature": "Feature",
                "unit": "Unit",
                "observed_value": "Observed",
                "healthy_mean": "Healthy Mean",
                "healthy_std": "Healthy Std",
                "delta": "Delta",
                "percent_diff": "% Diff",
                "z_score": "Z-Score",
                "outside_healthy_p10_p90": "Outside P10–P90",
            }
        )[["Feature", "Unit", "Observed", "Healthy Mean", "Healthy Std", "Delta", "% Diff", "Z-Score", "Outside P10–P90"]]
        st.dataframe(dev_df, width="stretch", hide_index=True)

        with st.expander("All 17 Sensor Summary Statistics for This Cycle"):
            s_rows = [
                {"Sensor": k, **v} for k, v in sensor_summary.items()
            ]
            st.dataframe(pd.DataFrame(s_rows), width="stretch", hide_index=True)

    # --- Tab 2: Engineering Calculations ---
    with tab_eng:
        eng = run_calculate_engineering_parameters(cycle_id)
        calc = eng["calculated_parameters"]
        elec = calc["electric_motor_input"]
        hyd = calc["working_circuit_hydraulic_power"]
        loss = calc["energy_conversion_and_losses"]
        therm = calc["thermal_and_cooling"]

        st.subheader(f"Deterministic Physics & Energy Analysis — Cycle {cycle_id}")
        st.caption(eng["alignment"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Motor Input Power (EPS1)", f"{elec['mean_power_kw']:.3f} kW", f"{elec['total_energy_kj']:.1f} kJ / 60 s")
        c2.metric("Working Hydraulic Power (PS2·FS1)", f"{hyd['cycle_mean_power_ps2_kw']:.3f} kW", f"{hyd['total_hydraulic_energy_kj']:.1f} kJ / 60 s")
        c3.metric("Electro-Hydraulic Ratio", f"{loss['electro_hydraulic_power_ratio_pct']:.2f}%", f"Dataset SE: {loss['dataset_se_mean_pct']:.2f}%")
        c4.metric("Total Power Loss (Thermal/Leak/Mech)", f"{loss['total_power_loss_kw']:.3f} kW", f"{loss['total_energy_dissipated_kj']:.1f} kJ dissipated")

        st.markdown(
            f"**Working-Circuit Details:** Active flow phase (`FS1 > 0.5 L/min`) covers "
            f"`{hyd['active_flow_phase_fraction']*100:.1f}%` of the cycle with mean flow "
            f"`{hyd['active_phase_mean_flow_lpm']:.3f} L/min`, active hydraulic power "
            f"`{hyd['active_phase_mean_hyd_power_kw']:.4f} kW`, and observed pressure offset "
            f"`PS1 - PS2 = {hyd['active_phase_ps1_minus_ps2_bar']:.2f} bar`."
        )
        st.markdown(
            f"**Thermal & Cooling Balance:** `TS1 = {therm['ts1_mean_c']:.2f} °C`, "
            f"`TS2 = {therm['ts2_mean_c']:.2f} °C` (`TS2 - TS1 = {therm['observed_ts2_minus_ts1_c']:+.2f} °C`), "
            f"Cooler drop `TS3 - TS4 = {therm['cooler_temp_drop_ts3_minus_ts4_c']:+.2f} °C`, "
            f"Virtual cooling power `CP = {therm['dataset_cooling_power_cp_kw']:.3f} kW`."
        )
        st.caption(therm.get("sensor_location_note", ""))

        st.subheader("Excluded / Unsupported Calculations")
        for item in eng["excluded_calculations"]:
            st.warning(f"**{item['parameter']} — {item['status']}:** {item['reason']}")

    # --- Tab 3: Agent Chat & Diagnostic Report ---
    with tab_agent:
        col_chat, col_hist = st.columns([1.4, 1.0])

        with col_chat:
            st.subheader("LangGraph Diagnostic Agent")
            for msg in st.session_state.chat_messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_prompt = st.chat_input(
                f"Ask about cycle {cycle_id}, pump leakage physics, or request a diagnostic report..."
            )
            if user_prompt:
                st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
                with st.chat_message("user"):
                    st.markdown(user_prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Running LangGraph agent..."):
                        agent = HydroGuardAgent()
                        result = agent.ask(
                            query=user_prompt,
                            cycle_id=cycle_id,
                            thread_id=st.session_state.thread_id,
                        )
                    st.markdown(result["answer"])
                    st.session_state.chat_messages.append({"role": "assistant", "content": result["answer"]})
                    st.session_state.tool_history.extend(result["tool_history"])

        with col_hist:
            st.subheader("Tool Execution History")
            if st.session_state.tool_history:
                for idx, entry in enumerate(reversed(st.session_state.tool_history[-12:]), 1):
                    label = f"[{idx}] {entry['tool']} ({entry['status']}) — args={entry['args']}"
                    with st.expander(label):
                        st.code(entry["output"][:2500], language="json")
            else:
                st.caption("Tool invocations made by the LangGraph agent will appear here.")

        st.divider()
        st.subheader(f"Evidence-Based Diagnostic Report — Cycle {cycle_id}")
        if st.button("Generate Verified Diagnostic Report", type="primary"):
            st.session_state.latest_report = run_generate_diagnostic_report(cycle_id)

        if st.session_state.latest_report and st.session_state.latest_report["cycle_id"] == cycle_id:
            rep = st.session_state.latest_report
            st.markdown(rep["report_markdown"])
            st.download_button(
                label="Download Diagnostic Report (.md)",
                data=rep["report_markdown"],
                file_name=f"hydroguard_cycle_{cycle_id}_report.md",
                mime="text/markdown",
            )

    # --- Tab 4: Actual Model Evaluation Results ---
    with tab_eval:
        st.subheader("Leakage-Free Model Evaluation Results")
        st.markdown(f"**Split Strategy:** {metadata['split_strategy']}")
        st.markdown(f"**Model Selection Rule:** {metadata.get('selection_criterion', '')} → Selected: **{metadata.get('selected_model_display_name', '')}**")
        st.markdown(
            f"**Dataset Split:** `{metadata['train_size']}` training cycles / "
            f"`{metadata['test_size']}` held-out test cycles (`seed = {metadata['random_seed']}`)."
        )

        comps = metadata.get("model_comparisons", {})
        leaky_m = metadata["leaky_random_cv_demonstration"]

        eval_rows = []
        for key in ["rf_102", "logreg_102", "rf_84", "logreg_84"]:
            if key not in comps:
                continue
            info = comps[key]
            t_m = info["held_out_test"]
            cv_info = info["train_cv"]
            eval_rows.append(
                {
                    "Model & Feature Set": info["display_name"] + (" [Selected]" if key == metadata.get("selected_model_key") else ""),
                    "Train-CV Acc": cv_info["accuracy_mean"],
                    "Train-CV Macro F1": cv_info["macro_f1_mean"],
                    "Test Acc": t_m["accuracy"],
                    "Test Macro Precision": t_m["macro_precision"],
                    "Test Macro Recall": t_m["macro_recall"],
                    "Test Macro F1": t_m["macro_f1"],
                    "Brier Score": t_m["multiclass_brier_score"],
                    "Log Loss": t_m["log_loss"],
                }
            )
        eval_rows.append(
            {
                "Model & Feature Set": "Random Forest 102 (Leaky Random 5-Fold CV — Warning Only)",
                "Train-CV Acc": leaky_m["rf_accuracy_mean"],
                "Train-CV Macro F1": leaky_m["rf_macro_f1_mean"],
                "Test Acc": None,
                "Test Macro Precision": None,
                "Test Macro Recall": None,
                "Test Macro F1": None,
                "Brier Score": None,
                "Log Loss": None,
            }
        )
        st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)
        st.caption(metadata["calibration_note"])
        if "why_logreg_outperformed_rf" in metadata:
            st.info(metadata["why_logreg_outperformed_rf"])

        audit = metadata.get("residual_leakage_audit", {})
        if audit:
            st.subheader("Residual Data Leakage & Cross-Cooler Generalization Audit")
            audit_rows = []
            for key, a_info in audit.get("models", {}).items():
                audit_rows.append(
                    {
                        "Model": comps.get(key, {}).get("display_name", key),
                        "5-Fold Block CV F1": a_info["standard_5fold_block_cv_f1"],
                        "Purged-Neighbor CV F1": a_info["purged_neighbor_block_cv_f1"],
                        "Purged Delta": a_info["purged_delta_f1"],
                        "Leave-One-Cooler-Out Mean F1": a_info["leave_one_cooler_out_mean_f1"],
                    }
                )
            st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)
            st.caption(audit.get("interpretation", ""))

        sel_m = metadata.get("selected_model_test_metrics", metadata["random_forest_test_metrics"])
        st.subheader(f"Per-Class Held-Out Test Performance ({metadata.get('selected_model_display_name', 'Selected Model')})")
        pc_rows = [
            {"Class": cls_name, **vals}
            for cls_name, vals in sel_m["per_class"].items()
        ]
        st.dataframe(pd.DataFrame(pc_rows), width="stretch", hide_index=True)

        img_col1, img_col2 = st.columns(2)
        cm_img = MODELS_DIR / "confusion_matrix.png"
        fi_img = MODELS_DIR / "feature_importance.png"
        if cm_img.is_file():
            img_col1.image(str(cm_img), caption="Held-out Blockwise Test Confusion Matrices (102 vs. 84 Features)")
        if fi_img.is_file():
            img_col2.image(str(fi_img), caption="Random Forest Importances vs. Logistic Regression Weights")

        eda_img = DATA_DIR / "processed" / "eda_overview.png"
        if eda_img.is_file():
            with st.expander("Exploratory Data Analysis Overview"):
                st.image(str(eda_img), caption="Exploratory Analysis Across 2,205 Real Operating Cycles")


if __name__ == "__main__":
    main()
