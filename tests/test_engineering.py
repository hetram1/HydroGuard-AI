"""Tests for deterministic physics-guided engineering calculations and exclusions."""

from __future__ import annotations

import numpy as np
import pytest

from src.engineering import (
    analyze_cycle_engineering,
    compute_hydraulic_power_kw,
    compute_volumetric_efficiency_pct,
)


def test_hydraulic_power_unit_conversion() -> None:
    # 150 bar * 8 L/min / 600 = 2.0 kW
    assert compute_hydraulic_power_kw(150.0, 8.0) == pytest.approx(2.0)

    dp = np.array([100.0, 120.0, 150.0])
    q = np.array([6.0, 5.0, 8.0])
    out = compute_hydraulic_power_kw(dp, q)
    assert np.allclose(out, np.array([1.0, 1.0, 2.0]))


def test_hydraulic_power_input_validation() -> None:
    with pytest.raises(ValueError, match="negative"):
        compute_hydraulic_power_kw(100.0, -1.0)
    with pytest.raises(ValueError, match="finite"):
        compute_hydraulic_power_kw(np.nan, 5.0)
    with pytest.raises(ValueError, match="shape"):
        compute_hydraulic_power_kw(np.array([1.0, 2.0]), np.array([1.0]))


def test_volumetric_efficiency_exclusion_and_valid_case() -> None:
    unsupported = compute_volumetric_efficiency_pct(actual_flow_lpm=6.5)
    assert unsupported["supported"] is False
    assert unsupported["value_pct"] is None
    assert "displacement" in unsupported["reason"].lower()

    supported = compute_volumetric_efficiency_pct(
        actual_flow_lpm=8.5,
        displacement_cc_rev=10.0,
        speed_rpm=1000.0,
    )
    assert supported["supported"] is True
    assert supported["theoretical_flow_lpm"] == pytest.approx(10.0)
    assert supported["value_pct"] == pytest.approx(85.0)


def test_cycle_engineering_alignment_losses_and_exclusions() -> None:
    healthy = analyze_cycle_engineering(1787)
    severe = analyze_cycle_engineering(1705)

    h_calc = healthy["calculated_parameters"]
    s_calc = severe["calculated_parameters"]

    # Power conservation: motor input > hydraulic working-circuit output
    assert h_calc["electric_motor_input"]["mean_power_kw"] > h_calc["working_circuit_hydraulic_power"]["cycle_mean_power_ps2_kw"]
    assert h_calc["energy_conversion_and_losses"]["total_power_loss_kw"] > 0.0

    # Under comparable cooler=100, valve=100, acc=130 conditions, severe leakage drops delivered flow & hydraulic power
    assert (
        s_calc["working_circuit_hydraulic_power"]["active_phase_mean_flow_lpm"]
        < h_calc["working_circuit_hydraulic_power"]["active_phase_mean_flow_lpm"]
    )
    assert (
        s_calc["energy_conversion_and_losses"]["electro_hydraulic_power_ratio_pct"]
        < h_calc["energy_conversion_and_losses"]["electro_hydraulic_power_ratio_pct"]
    )

    # Unsupported calculations must be explicitly excluded
    excluded_names = {item["parameter"] for item in severe["excluded_calculations"]}
    assert any("Volumetric Efficiency" in name for name in excluded_names)
    assert any("Component-Specific Pump Differential Power" in name for name in excluded_names)
    assert any("Viscosity" in name for name in excluded_names)
    assert any("Shaft Mechanical Power" in name for name in excluded_names)
    assert "observed_ts2_minus_ts1_c" in s_calc["thermal_and_cooling"]
    assert "exploratory_power_ps2_minus_ps3_kw" in s_calc["working_circuit_hydraulic_power"]
