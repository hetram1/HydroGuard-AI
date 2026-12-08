---
title: "UCI Condition Monitoring of Hydraulic Systems — Official Dataset Documentation"
source_url: "https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems"
doi: "10.24432/C5CW21"
license: "CC BY 4.0"
citation: "Helwig, N., Pignanelli, E., & Schütze, A. (2015/2018). Condition Monitoring of Hydraulic Systems. UCI Machine Learning Repository."
---

# Official Dataset Overview and Sensor Specification

The Condition Monitoring of Hydraulic Systems dataset was experimentally recorded by ZeMA gGmbH (Saarbrücken, Germany) on a hydraulic test rig consisting of a primary working circuit and a secondary cooling-filtration circuit connected through a shared oil tank. The system cyclically repeats constant 60-second load cycles while four hydraulic component states (cooler, valve, internal pump leakage, and hydraulic accumulator) are systematically and reversibly varied across multiple severity grades.

## Dataset Dimensions and Integrity

- Total operating cycles (instances): 2,205 cycles of 60 seconds each.
- Total attributes per cycle: 43,680 continuous numeric readings across 17 channels.
- Missing values: None (verified 0 missing entries across all 17 files).

## Sensor Channels, Units, and Sampling Rates

1. **PS1 to PS6 (Pressure sensors)**: Measured in `bar` at **100 Hz** (6,000 samples per 60 s cycle per sensor).
2. **EPS1 (Electric motor power)**: Measured in `W` at **100 Hz** (6,000 samples per cycle).
3. **FS1 and FS2 (Volume flow sensors)**: Measured in `l/min` at **10 Hz** (600 samples per cycle per sensor).
4. **TS1 to TS4 (Temperature sensors)**: Measured in `°C` at **1 Hz** (60 samples per cycle per sensor).
5. **VS1 (Vibration sensor)**: Measured in `mm/s` at **1 Hz** (60 samples per cycle).
6. **CE (Virtual cooling efficiency sensor)**: Measured in `%` at **1 Hz** (60 samples per cycle).
7. **CP (Virtual cooling power sensor)**: Measured in `kW` at **1 Hz** (60 samples per cycle).
8. **SE (Efficiency factor sensor)**: Measured in `%` at **1 Hz** (60 samples per cycle).

## Ground-Truth Condition Labels (`profile.txt`)

Each row of `profile.txt` contains five cycle-wise condition annotations:

- **Cooler condition (%)**: `3` (close to total failure, 732 cycles), `20` (reduced efficiency, 732 cycles), `100` (full efficiency, 741 cycles).
- **Valve condition (%)**: `100` (optimal switching behavior, 1,125 cycles), `90` (small lag, 360 cycles), `80` (severe lag, 360 cycles), `73` (close to total failure, 360 cycles).
- **Internal pump leakage**: `0` (no leakage, 1,221 cycles), `1` (weak leakage, 492 cycles), `2` (severe leakage, 492 cycles).
- **Hydraulic accumulator (bar)**: `130` (optimal pressure, 599 cycles), `115` (slightly reduced pressure, 399 cycles), `100` (severely reduced pressure, 399 cycles), `90` (close to total failure, 808 cycles).
- **Stable flag**: `0` (conditions were stable, 1,449 cycles), `1` (static conditions might not have been reached yet, 756 cycles).

## Experimental vs. Natural Industrial Failures

It is critical to distinguish **experimentally introduced faults** from naturally occurring industrial pump failures. In the ZeMA test rig, internal pump leakage was deliberately and reversibly induced under controlled test-bench schedules across discrete severity levels (`0`, `1`, `2`) while repeating fixed 60-second load profiles. Real industrial machinery experiences continuous progressive wear, variable duty cycles, fluid contamination, aeration/cavitation, and site-specific thermal dynamics that differ from laboratory test-rig step changes.
