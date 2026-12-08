---
title: "ZeMA Hydraulic Test Rig Architecture and Multi-Fault Condition Monitoring Literature"
source_url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC11729634/"
doi: "10.1109/I2MTC.2015.7151267"
license: "CC BY 4.0 / CC BY-NC 4.0 (attributed academic summaries)"
citation: "Helwig et al. (IEEE I2MTC 2015); Khan et al. (Sensors 2023, PMC10459304); Yildirim et al. (Heliyon 2024, PMC11729634)."
---

# Experimental Test Rig Architecture and Multi-Fault Interactions

According to Helwig, Pignanelli, and Schütze (IEEE I2MTC 2015) and open-access studies analyzing the ZeMA test rig (Yildirim et al., *Heliyon* 2024, `PMC11729634`; Khan et al., *Sensors* 2023, `PMC10459304`), the experimental apparatus comprises two interconnected hydraulic loops connected via a shared oil reservoir:

1. **Primary Working Circuit**: Contains the main pump (`MP1`), four switchable hydraulic accumulators (`A1–A4`), a filter (`F1`), and load/switching valves (including the variable proportional/switching valve). It executes cyclic 60-second stepped load profiles monitored by pressure sensors (`PS1–PS3`), electric motor power (`EPS1`), working volume flow (`FS1`), and system efficiency (`SE`).
2. **Secondary Cooling-Filtration Circuit**: Contains a secondary circulation pump (`SP1`), filter (`F2`), and oil cooler (`C1`) monitored by secondary pressures (`PS4–PS6`), cooling flow (`FS2`), temperatures (`TS3`, `TS4`), virtual cooling efficiency (`CE`), and virtual cooling power (`CP`).

## Virtual Sensor Dependencies (`CE`, `CP`, `SE`)

Open-access documentation in Yildirim et al. (`PMC11729634`) notes how the virtual channels combine physical transducers:
- **Cooling Efficiency (`CE`, %)**: Derived from cooler inlet/outlet temperatures (`TS3`, `TS4`) and ambient temperature ($T_{\text{amb}}$).
- **Cooling Power (`CP`, kW)**: Formulated from temperature difference (`TS3`, `TS4`) and circuit operating measurements (`FS2`, `EPS1`, `FS1`, `PS2`).
- **System Efficiency Factor (`SE`, %)**: Reflects the ratio of delivered primary hydraulic power to electric motor input power (`EPS1`, `FS1`, `PS2`). Empirical alignment checks on steady load segments confirm close agreement between `(PS2 * FS1 / 600) / (EPS1 / 1000) * 100` and `SE`.

## Multi-Fault Superposition and Diagnostic Ambiguity

Four component faults are superimposed across the 2,205 cycles. As reported by Helwig et al. (2015) and Yildirim et al. (`PMC11729634`):
- Cooler and valve faults produce strong, distinct signatures, whereas **internal pump leakage** and especially **accumulator gas degradation** interact across shared pressure and flow signals.
- Valve lag (`valve_condition < 100%`) alters transient switching and mean flow `FS1`, while cooler degradation (`cooler_condition = 3%` or `20%`) shifts bulk oil temperature (`TS1–TS4`) across 35 °C to 58 °C, changing baseline fluid viscosity and steady-state flow.
- Moreover, 756 cycles have `stable_flag = 1`, meaning thermal or static equilibrium had not yet been reached during warm-up or cool-down transitions.
- Therefore, diagnosing internal pump leakage from a single cycle requires evaluating multiple features (`FS1`, `SE`, `EPS1`, `PS1–PS3`) relative to comparable oil-temperature operating baselines and explicitly reporting uncertainty when confidence scores are close or operating conditions are transitional.
