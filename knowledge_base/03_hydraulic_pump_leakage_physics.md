---
title: "Fluid Mechanics and Thermodynamic Principles of Hydraulic Pump Internal Leakage"
source_url: "https://doi.org/10.1109/I2MTC.2015.7151267"
license: "Original engineering synthesis referencing standard fluid mechanics principles and UCI/ZeMA system context"
citation: "Standard Fluid Power & Thermodynamics Principles; external field check-out guide cited at https://www.evolutionmotion.com/data-sheet/troubleshooting-tips-for-hydraulic-systems/ (Evolution Motion Solutions, Design Data Sheet 63)."
---

# Engineering Principles of Internal Pump Leakage

## 1. Hydraulic Power and Unit Conversions

Fluid power transmitted across a pressure differential $\Delta p$ at volumetric flow rate $Q$ is given by:

$$P_{\text{hyd}} = \Delta p \times Q$$

Using standard industrial units where $\Delta p$ is measured in `bar` ($1\text{ bar} = 10^5\text{ Pa}$) and $Q$ is measured in `L/min` ($1\text{ L/min} = \frac{1}{60{,}000}\text{ m}^3/\text{s}$):

$$P_{\text{hyd}}\text{ (kW)} = \frac{\Delta p\text{ (bar)} \times Q\text{ (L/min)}}{600}$$

Valid application requires that $\Delta p$ and $Q$ belong to the **same physical component or circuit branch** and are **time-aligned** to the same sampling grid before computing instantaneous or cycle-averaged power. Electrical motor input power (`EPS1`, measured in Watts) must never be confused with hydraulic output power; their difference ($P_{\text{elec}} - P_{\text{hyd}}$) represents motor, mechanical, throttling, and volumetric losses.

## 2. Volumetric Efficiency and Measurement Boundaries

Pump volumetric efficiency quantifies internal flow losses relative to ideal geometric displacement delivery:

$$\eta_v\text{ (\%)} = \frac{Q_{\text{actual}}}{Q_{\text{theoretical}}} \times 100, \qquad Q_{\text{theoretical}} = \frac{V_d \cdot N}{1000}\text{ (L/min)}$$

where $V_d$ is pump displacement ($\text{cm}^3/\text{rev}$) and $N$ is shaft rotational speed ($\text{rpm}$). **Important constraint**: Volumetric efficiency cannot be computed unless $V_d$, $N$, or verified $Q_{\text{theoretical}}$ (or an independent case-drain leakage flow measurement) is available. Because the UCI Hydraulic Systems documentation does not specify $V_d$, $N$, or rated flow, exact $\eta_v$ must not be fabricated; instead, working-circuit flow (`FS1`) is compared against healthy cycles under comparable operating conditions.

## 3. Effect of Internal Leakage on Flow, Power, and Losses

Internal pump leakage occurs when pressurized fluid bypasses internal clearances (e.g., across piston-bore clearances, gear tips, or valve plates—or across an experimental bypass orifice on a test rig) back toward the low-pressure suction or tank line:
- **Delivered Flow (`FS1`)**: Under comparable load pressure and temperature, higher internal leakage diverts a larger fraction of displaced fluid back to the low-pressure side, reducing delivered working-circuit flow `FS1`.
- **Motor Power (`EPS1`) & Efficiency (`SE`)**: When pressure is maintained by the load/relief system, the pump must still pressurize bypassed fluid, elevating or sustaining electric power input `EPS1` while useful hydraulic power decreases—lowering overall system efficiency `SE`.
- **Thermodynamic Energy Conversion (First Law)**: Bypass flow experiences an irreversible pressure drop $\Delta p$ without producing useful shaft or actuator work. By steady-flow energy conservation (isenthalpic throttling / viscous dissipation), the lost hydraulic power $\Delta p \cdot Q_{\text{leak}}$ converts directly into internal thermal energy, raising fluid temperature (`TS1`, `TS2`) and increasing thermal load on the cooling circuit.

## 4. Influence of Oil Temperature and Fluid Viscosity

In narrow pump clearances, laminar leakage flow follows Poiseuille-type scaling:

$$Q_{\text{leak}} \propto \frac{\Delta p \cdot h^3}{\mu(T) \cdot L}$$

where $h$ is clearance height, $L$ is leakage path length, and $\mu(T)$ is dynamic oil viscosity. Mineral hydraulic oil viscosity drops strongly and nonlinearly as oil temperature $T$ rises. Consequently, warmer operating conditions (elevated `TS1–TS4`, such as when cooler efficiency is reduced) thin the fluid film and increase internal leakage for a fixed clearance and pressure drop. Exact dynamic or kinematic viscosity ($\mu$, $\nu$) must not be computed unless verified fluid specifications (e.g., ISO VG grade, density, and viscosity-temperature parameters) are known.

## 5. General Troubleshooting vs. Equipment-Specific Manuals

General hydraulic troubleshooting procedures (such as Evolution Motion Solutions Design Data Sheet 63, which outlines systematic check-out steps from inlet strainer inspection to relief-valve isolation and pump flow-under-pressure testing) provide conceptual guidance for field diagnostics. However, general guidelines are **not equipment-specific OEM manuals** for the ZeMA test rig and must not be cited as manufacturer tolerances or repair specifications for specific industrial pump models.
