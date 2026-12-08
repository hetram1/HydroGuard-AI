"""Deterministic physics-guided hydraulic and thermodynamic calculations."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import CYCLE_DURATION_SEC, RAW_DATA_DIR
from src.preprocessing import align_cycle_signals, validate_cycle_id


def compute_hydraulic_power_kw(
    delta_p_bar: np.ndarray | float,
    flow_lpm: np.ndarray | float,
) -> np.ndarray | float:
    """Compute hydraulic power in kW from pressure difference (bar) and flow (L/min).

    Formula: P (kW) = (delta_p_bar * 1e5 Pa) * (flow_lpm / 60000 m^3/s) / 1000
                    = delta_p_bar * flow_lpm / 600.
    """
    dp = np.asarray(delta_p_bar, dtype=np.float64)
    q = np.asarray(flow_lpm, dtype=np.float64)
    if dp.shape != q.shape:
        raise ValueError(f"Pressure shape {dp.shape} does not match flow shape {q.shape}.")
    if not (np.all(np.isfinite(dp)) and np.all(np.isfinite(q))):
        raise ValueError("Pressure and flow inputs must be finite.")
    if np.any(q < 0):
        raise ValueError("Volumetric flow rate cannot be negative.")
    result = (dp * q) / 600.0
    if np.ndim(delta_p_bar) == 0 and np.ndim(flow_lpm) == 0:
        return float(result)
    return result


def compute_volumetric_efficiency_pct(
    actual_flow_lpm: float,
    theoretical_flow_lpm: float | None = None,
    displacement_cc_rev: float | None = None,
    speed_rpm: float | None = None,
) -> dict[str, Any]:
    """Compute pump volumetric efficiency (%) only when verified parameters exist.

    Efficiency = (Actual flow / Theoretical flow) * 100.
    """
    if actual_flow_lpm < 0 or not np.isfinite(actual_flow_lpm):
        raise ValueError("actual_flow_lpm must be finite and non-negative.")

    q_th = theoretical_flow_lpm
    if q_th is None and displacement_cc_rev is not None and speed_rpm is not None:
        if displacement_cc_rev <= 0 or speed_rpm <= 0:
            raise ValueError("Pump displacement and rotational speed must be positive.")
        q_th = (float(displacement_cc_rev) * float(speed_rpm)) / 1000.0

    if q_th is None or not np.isfinite(q_th) or q_th <= 0:
        return {
            "supported": False,
            "value_pct": None,
            "reason": (
                "Cannot compute volumetric efficiency: theoretical flow, pump displacement "
                "(cm^3/rev), and rotational speed (rpm) are not provided in the UCI dataset."
            ),
        }

    eff = (float(actual_flow_lpm) / float(q_th)) * 100.0
    return {
        "supported": True,
        "value_pct": round(eff, 3),
        "theoretical_flow_lpm": round(float(q_th), 4),
    }


def analyze_cycle_engineering(
    cycle_id: int,
    raw_dir=RAW_DATA_DIR,
) -> dict[str, Any]:
    """Perform deterministic, time-aligned physics calculations for one 60 s operating cycle.

    Strictly avoids assuming unverified fluid properties, pump displacement/speed,
    or unavailable mechanical shaft torque measurements.
    """
    cid = validate_cycle_id(cycle_id)

    # Align fast primary signals cleanly at 10 Hz (600 points over 60 s)
    df_10hz = align_cycle_signals(
        cid,
        sensors=["PS1", "PS2", "PS3", "EPS1", "FS1", "FS2"],
        target_hz=10,
        raw_dir=raw_dir,
    )
    # Load 1 Hz thermal & virtual efficiency signals (60 points over 60 s)
    df_1hz = align_cycle_signals(
        cid,
        sensors=["TS1", "TS2", "TS3", "TS4", "CE", "CP", "SE"],
        target_hz=1,
        raw_dir=raw_dir,
    )

    dt_10hz = 0.1
    ps1 = df_10hz["PS1"].to_numpy()
    ps2 = df_10hz["PS2"].to_numpy()
    ps3 = df_10hz["PS3"].to_numpy()
    fs1 = np.maximum(df_10hz["FS1"].to_numpy(), 0.0)
    eps1_kw = df_10hz["EPS1"].to_numpy() / 1000.0

    # Working-circuit hydraulic power using documented primary sensors PS2 (gauge) and FS1
    p_hyd_ps2_kw = compute_hydraulic_power_kw(ps2, fs1)
    # Exploratory sensitivity check using (PS2 - PS3); tap pairing is not explicitly documented
    delta_p_ps2_ps3 = np.maximum(ps2 - ps3, 0.0)
    p_hyd_net_kw = compute_hydraulic_power_kw(delta_p_ps2_ps3, fs1)

    active_mask = fs1 > 0.5
    active_fraction = float(np.mean(active_mask))

    mean_elec_kw = float(np.mean(eps1_kw))
    peak_elec_kw = float(np.max(eps1_kw))
    total_elec_energy_kj = float(np.sum(eps1_kw) * dt_10hz)

    mean_hyd_ps2_kw = float(np.mean(p_hyd_ps2_kw))
    peak_hyd_ps2_kw = float(np.max(p_hyd_ps2_kw))
    total_hyd_ps2_kj = float(np.sum(p_hyd_ps2_kw) * dt_10hz)
    mean_hyd_net_kw = float(np.mean(p_hyd_net_kw))

    if np.any(active_mask):
        active_hyd_kw = float(np.mean(p_hyd_ps2_kw[active_mask]))
        active_elec_kw = float(np.mean(eps1_kw[active_mask]))
        active_ps1_minus_ps2_bar = float(np.mean(ps1[active_mask] - ps2[active_mask]))
        active_flow_lpm = float(np.mean(fs1[active_mask]))
    else:
        active_hyd_kw = 0.0
        active_elec_kw = mean_elec_kw
        active_ps1_minus_ps2_bar = float(np.mean(ps1 - ps2))
        active_flow_lpm = 0.0

    power_ratio_pct = (mean_hyd_ps2_kw / mean_elec_kw * 100.0) if mean_elec_kw > 0 else 0.0
    unaccounted_loss_kw = mean_elec_kw - mean_hyd_ps2_kw
    unaccounted_loss_kj = total_elec_energy_kj - total_hyd_ps2_kj

    ts1_mean = float(df_1hz["TS1"].mean())
    ts2_mean = float(df_1hz["TS2"].mean())
    ts3_mean = float(df_1hz["TS3"].mean())
    ts4_mean = float(df_1hz["TS4"].mean())
    se_mean = float(df_1hz["SE"].mean())
    cp_mean_kw = float(df_1hz["CP"].mean())
    ce_mean_pct = float(df_1hz["CE"].mean())

    vol_eff_check = compute_volumetric_efficiency_pct(actual_flow_lpm=float(np.mean(fs1)))

    return {
        "cycle_id": cid,
        "cycle_duration_s": CYCLE_DURATION_SEC,
        "alignment": "100 Hz sensors (PS1, PS2, PS3, EPS1) block-averaged to 10 Hz to match FS1 (600 aligned samples).",
        "calculated_parameters": {
            "electric_motor_input": {
                "mean_power_kw": round(mean_elec_kw, 4),
                "peak_power_kw": round(peak_elec_kw, 4),
                "total_energy_kj": round(total_elec_energy_kj, 3),
                "sensor": "EPS1 (W -> kW)",
            },
            "working_circuit_hydraulic_power": {
                "cycle_mean_power_ps2_kw": round(mean_hyd_ps2_kw, 4),
                "exploratory_power_ps2_minus_ps3_kw": round(mean_hyd_net_kw, 4),
                "peak_power_ps2_kw": round(peak_hyd_ps2_kw, 4),
                "total_hydraulic_energy_kj": round(total_hyd_ps2_kj, 3),
                "active_flow_phase_fraction": round(active_fraction, 3),
                "active_phase_mean_flow_lpm": round(active_flow_lpm, 3),
                "active_phase_mean_hyd_power_kw": round(active_hyd_kw, 4),
                "active_phase_mean_elec_power_kw": round(active_elec_kw, 4),
                "active_phase_ps1_minus_ps2_bar": round(active_ps1_minus_ps2_bar, 3),
                "equation": "P (kW) = (p_bar * Q_lpm) / 600",
                "physical_basis": (
                    "Computed using documented primary working-circuit channels PS2 (gauge pressure "
                    "referenced to 0 bar atmospheric) and FS1 (volume flow), aligned at 10 Hz. "
                    "Yildirim et al. (PMC11729634) document PS2, FS1, and EPS1 together in the virtual "
                    "CP/SE formulations, and steady-state (PS2*FS1/600)/(EPS1/1000)*100 matches SE within <0.15% MAE. "
                    "Exploratory PS2-PS3 power is advisory only because exact pipe locations of PS1 and PS3 "
                    "are not itemized in the public UCI documentation.txt."
                ),
            },
            "energy_conversion_and_losses": {
                "electro_hydraulic_power_ratio_pct": round(power_ratio_pct, 3),
                "dataset_se_mean_pct": round(se_mean, 3),
                "total_power_loss_kw": round(unaccounted_loss_kw, 4),
                "total_energy_dissipated_kj": round(unaccounted_loss_kj, 3),
                "thermodynamic_interpretation": (
                    "Total loss (P_elec - P_hyd,PS2) aggregates electric motor losses, mechanical friction, "
                    "valve/line throttling losses, and internal pump bypass leakage energy converted to "
                    "internal thermal energy in the hydraulic oil."
                ),
            },
            "thermal_and_cooling": {
                "ts1_mean_c": round(ts1_mean, 3),
                "ts2_mean_c": round(ts2_mean, 3),
                "ts3_cooler_inlet_mean_c": round(ts3_mean, 3),
                "ts4_cooler_outlet_mean_c": round(ts4_mean, 3),
                "observed_ts2_minus_ts1_c": round(ts2_mean - ts1_mean, 3),
                "cooler_temp_drop_ts3_minus_ts4_c": round(ts3_mean - ts4_mean, 3),
                "dataset_cooling_power_cp_kw": round(cp_mean_kw, 4),
                "dataset_cooling_efficiency_ce_pct": round(ce_mean_pct, 3),
                "sensor_location_note": (
                    "TS3, TS4, and FS2 are documented cooler-circuit measurements (PMC11729634); "
                    "exact pipe locations of TS1 and TS2 are not itemized in public UCI documentation.txt."
                ),
            },
        },
        "excluded_calculations": [
            {
                "parameter": "Pump Volumetric Efficiency (eta_v)",
                "status": "Excluded",
                "reason": vol_eff_check["reason"],
            },
            {
                "parameter": "Component-Specific Pump Differential Power (delta_p_pump * Q_pump_discharge)",
                "status": "Excluded",
                "reason": (
                    "Public UCI documentation does not itemize suction vs. pump-outlet tap locations "
                    "or pre-bypass pump discharge flow before internal leakage diversion; only working-circuit "
                    "delivered power at PS2 and FS1 can be computed transparently."
                ),
            },
            {
                "parameter": "Dynamic/Kinematic Viscosity (mu, nu) & Laminar Leakage Flow Rate (Q_L)",
                "status": "Excluded",
                "reason": (
                    "Official dataset documentation does not provide hydraulic fluid ISO VG grade, "
                    "density/specific-heat tables, viscosity-temperature curve, or internal clearance geometry. "
                    "Qualitatively, higher oil temperature (TS1-TS4) reduces fluid viscosity, which increases "
                    "pressure-driven laminar leakage across fixed clearances (Q_L proportional to delta_p / mu)."
                ),
            },
            {
                "parameter": "Pump Shaft Mechanical Power (P_shaft)",
                "status": "Excluded",
                "reason": (
                    "Only electrical motor input power (EPS1) is recorded; motor efficiency curve, "
                    "shaft torque, and rotational speed are unavailable, so electrical input power must not "
                    "be equated to mechanical shaft power or hydraulic output power."
                ),
            },
        ],
    }
