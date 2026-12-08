"""Reproducible preprocessing, validation, multi-rate alignment, and feature extraction."""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    CYCLE_DURATION_SEC,
    METADATA_COLUMNS,
    NUM_CYCLES,
    PHYSICAL_SENSOR_NAMES,
    PROCESSED_DATA_DIR,
    PROFILE_COLUMNS,
    PUMP_LEAKAGE_LABELS,
    RAW_DATA_DIR,
    SENSOR_MAP,
    SENSOR_NAMES,
    SENSOR_SPECS,
    STAT_NAMES,
)

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: list[str] = [
    f"{sensor}_{stat}" for sensor in SENSOR_NAMES for stat in STAT_NAMES
]
PHYSICAL_FEATURE_COLUMNS: list[str] = [
    f"{sensor}_{stat}" for sensor in PHYSICAL_SENSOR_NAMES for stat in STAT_NAMES
]


def validate_cycle_id(cycle_id: int) -> int:
    """Validate that cycle_id is an integer within [0, NUM_CYCLES - 1]."""
    if isinstance(cycle_id, bool) or not isinstance(cycle_id, (int, np.integer)):
        raise ValueError(f"cycle_id must be an integer, got {type(cycle_id).__name__}.")
    cid = int(cycle_id)
    if cid < 0 or cid >= NUM_CYCLES:
        raise ValueError(
            f"cycle_id {cid} is out of valid range [0, {NUM_CYCLES - 1}]."
        )
    return cid


def load_profile(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load and validate profile.txt ground-truth condition vectors."""
    profile_path = Path(raw_dir) / "profile.txt"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Missing profile file: {profile_path}")

    arr = np.loadtxt(profile_path, delimiter="\t")
    if arr.shape != (NUM_CYCLES, len(PROFILE_COLUMNS)):
        raise ValueError(
            f"Unexpected profile.txt shape {arr.shape}; expected {(NUM_CYCLES, len(PROFILE_COLUMNS))}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("profile.txt contains non-finite values.")

    df = pd.DataFrame(arr.astype(np.int64), columns=PROFILE_COLUMNS)
    invalid_leak = set(df["pump_leakage"].unique()) - set(PUMP_LEAKAGE_LABELS.keys())
    if invalid_leak:
        raise ValueError(f"Unexpected pump_leakage labels in profile.txt: {invalid_leak}")

    df.insert(0, "cycle_id", np.arange(NUM_CYCLES, dtype=np.int64))

    # Identify contiguous experimental blocks to prevent temporal/block data leakage
    pump_vals = df["pump_leakage"].to_numpy()
    pump_changes = pump_vals[1:] != pump_vals[:-1]
    df["pump_block_id"] = np.concatenate([[0], np.cumsum(pump_changes)]).astype(np.int64)

    joint_vals = df[["cooler_condition", "valve_condition", "pump_leakage", "accumulator_pressure"]].to_numpy()
    joint_changes = np.any(joint_vals[1:] != joint_vals[:-1], axis=1)
    df["joint_block_id"] = np.concatenate([[0], np.cumsum(joint_changes)]).astype(np.int64)

    df["pump_leakage_label"] = df["pump_leakage"].map(PUMP_LEAKAGE_LABELS)
    return df


def load_sensor_matrix(sensor_name: str, raw_dir: Path = RAW_DATA_DIR) -> np.ndarray:
    """Load and validate a single raw sensor matrix of shape (2205, 60 * sampling_hz)."""
    if sensor_name not in SENSOR_MAP:
        raise ValueError(f"Unknown sensor '{sensor_name}'. Valid sensors: {SENSOR_NAMES}")
    spec = SENSOR_MAP[sensor_name]
    path = Path(raw_dir) / f"{sensor_name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw sensor file: {path}")

    arr = np.loadtxt(path, delimiter="\t", dtype=np.float64)
    expected_shape = (NUM_CYCLES, spec.samples_per_cycle)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Sensor {sensor_name} shape {arr.shape} does not match expected {expected_shape}."
        )
    if not np.all(np.isfinite(arr)):
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        raise ValueError(
            f"Sensor {sensor_name} contains non-finite values (NaN={nan_count}, Inf={inf_count})."
        )
    return arr


def load_cycle_raw_signals(
    cycle_id: int,
    sensors: Iterable[str] = SENSOR_NAMES,
    raw_dir: Path = RAW_DATA_DIR,
) -> dict[str, np.ndarray]:
    """Load exact native-rate 1D time series for a single operating cycle."""
    cid = validate_cycle_id(cycle_id)
    signals: dict[str, np.ndarray] = {}
    for sensor_name in sensors:
        if sensor_name not in SENSOR_MAP:
            raise ValueError(f"Unknown sensor '{sensor_name}'.")
        spec = SENSOR_MAP[sensor_name]
        path = Path(raw_dir) / f"{sensor_name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw sensor file: {path}")
        # Read only the target cycle row for low memory/latency during single-cycle queries
        with path.open("r", encoding="utf-8") as fh:
            line = None
            for idx, current_line in enumerate(fh):
                if idx == cid:
                    line = current_line
                    break
        if line is None:
            raise IndexError(f"Cycle {cid} not found in {path}.")
        arr = np.fromstring(line.strip(), sep="\t", dtype=np.float64)
        if arr.size != spec.samples_per_cycle:
            raise ValueError(
                f"Cycle {cid} sensor {sensor_name} length {arr.size} != {spec.samples_per_cycle}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Cycle {cid} sensor {sensor_name} contains missing/non-finite values.")
        signals[sensor_name] = arr
    return signals


def downsample_by_block_mean(signal: np.ndarray, source_hz: int, target_hz: int) -> np.ndarray:
    """Block-average a 60-second time series from source_hz down to target_hz."""
    if source_hz < target_hz or source_hz % target_hz != 0:
        raise ValueError(
            f"Cannot block-average from {source_hz} Hz to {target_hz} Hz cleanly."
        )
    expected_len = source_hz * CYCLE_DURATION_SEC
    if signal.shape != (expected_len,):
        raise ValueError(f"Signal shape {signal.shape} != expected ({expected_len},).")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Cannot resample signal containing NaN or Inf values.")
    factor = source_hz // target_hz
    if factor == 1:
        return signal.astype(np.float64, copy=True)
    return signal.reshape(target_hz * CYCLE_DURATION_SEC, factor).mean(axis=1)


def align_cycle_signals(
    cycle_id: int,
    sensors: Iterable[str] = SENSOR_NAMES,
    target_hz: int = 1,
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Align multi-rate cycle sensors onto a uniform time grid via block-averaging."""
    sensor_list = list(sensors)
    for name in sensor_list:
        if SENSOR_MAP[name].sampling_hz < target_hz:
            raise ValueError(
                f"Sensor {name} ({SENSOR_MAP[name].sampling_hz} Hz) is slower than target {target_hz} Hz; "
                "refusing artificial upsampling."
            )

    raw_signals = load_cycle_raw_signals(cycle_id, sensors=sensor_list, raw_dir=raw_dir)
    n_steps = target_hz * CYCLE_DURATION_SEC
    aligned: dict[str, np.ndarray] = {
        "time_s": np.arange(n_steps, dtype=np.float64) / float(target_hz)
    }
    for name in sensor_list:
        aligned[name] = downsample_by_block_mean(
            raw_signals[name],
            source_hz=SENSOR_MAP[name].sampling_hz,
            target_hz=target_hz,
        )
    return pd.DataFrame(aligned)


def extract_sensor_statistics(matrix: np.ndarray, sensor_name: str) -> pd.DataFrame:
    """Compute cycle-wise statistical features (mean, std, min, max, rms, range)."""
    if matrix.ndim != 2 or matrix.shape[0] != NUM_CYCLES:
        raise ValueError(
            f"Expected 2D matrix with {NUM_CYCLES} rows for {sensor_name}, got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Non-finite values in sensor matrix {sensor_name}.")

    s_mean = matrix.mean(axis=1)
    s_std = matrix.std(axis=1)
    s_min = matrix.min(axis=1)
    s_max = matrix.max(axis=1)
    s_rms = np.sqrt(np.mean(np.square(matrix), axis=1))
    s_range = s_max - s_min

    cols = [f"{sensor_name}_{stat}" for stat in STAT_NAMES]
    data = np.column_stack([s_mean, s_std, s_min, s_max, s_rms, s_range])
    return pd.DataFrame(data, columns=cols)


def build_feature_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    save: bool = True,
) -> pd.DataFrame:
    """Validate raw data, extract 102 statistical features, and optionally save CSV + summary."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    meta_df = load_profile(raw_dir)
    feature_frames: list[pd.DataFrame] = []
    sensor_validation: dict[str, dict[str, object]] = {}

    for spec in SENSOR_SPECS:
        matrix = load_sensor_matrix(spec.name, raw_dir=raw_dir)
        stats_df = extract_sensor_statistics(matrix, spec.name)
        feature_frames.append(stats_df)
        sensor_validation[spec.name] = {
            "quantity": spec.quantity,
            "unit": spec.unit,
            "sampling_hz": spec.sampling_hz,
            "shape": list(matrix.shape),
            "missing_count": 0,
            "global_min": float(matrix.min()),
            "global_mean": float(matrix.mean()),
            "global_max": float(matrix.max()),
        }

    full_df = pd.concat([meta_df, *feature_frames], axis=1)

    # Sanity check: ensure zero leakage columns inside FEATURE_COLUMNS
    overlap = set(FEATURE_COLUMNS).intersection(METADATA_COLUMNS)
    if overlap:
        raise RuntimeError(f"Feature/metadata column overlap detected: {overlap}")

    if save:
        processed_dir.mkdir(parents=True, exist_ok=True)
        out_csv = processed_dir / "hydraulic_features.csv"
        full_df.to_csv(out_csv, index=False)

        summary = {
            "num_cycles": int(len(full_df)),
            "num_features": len(FEATURE_COLUMNS),
            "feature_columns": FEATURE_COLUMNS,
            "metadata_columns": METADATA_COLUMNS,
            "pump_leakage_counts": {
                int(k): int(v)
                for k, v in full_df["pump_leakage"].value_counts().sort_index().items()
            },
            "stable_flag_counts": {
                int(k): int(v)
                for k, v in full_df["stable_flag"].value_counts().sort_index().items()
            },
            "num_pump_blocks": int(full_df["pump_block_id"].nunique()),
            "num_joint_blocks": int(full_df["joint_block_id"].nunique()),
            "lag1_autocorrelation": {
                col: round(float(full_df[col].autocorr(lag=1)), 5)
                for col in ["TS1_mean", "FS1_mean", "PS1_mean", "PS2_mean", "EPS1_mean", "SE_mean"]
            },
            "sensor_validation": sensor_validation,
        }
        (processed_dir / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        logger.info("Saved processed dataset (%s) and summary to %s", full_df.shape, processed_dir)

    return full_df


@lru_cache(maxsize=2)
def _load_cached_csv(csv_path_str: str) -> pd.DataFrame:
    return pd.read_csv(csv_path_str)


def clear_dataset_cache() -> None:
    """Clear cached processed DataFrame (useful in tests)."""
    _load_cached_csv.cache_clear()


def load_processed_dataset(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Load preprocessed hydraulic_features.csv (building it if not yet created)."""
    csv_path = Path(processed_dir) / "hydraulic_features.csv"
    if not csv_path.is_file():
        return build_feature_dataset(raw_dir=RAW_DATA_DIR, processed_dir=processed_dir, save=True)
    return _load_cached_csv(str(csv_path.resolve()))


def get_cycle_feature_row(
    cycle_id: int,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> pd.Series:
    """Retrieve a single cycle's row from the processed dataset safely."""
    cid = validate_cycle_id(cycle_id)
    df = load_processed_dataset(processed_dir=processed_dir)
    match = df.loc[df["cycle_id"] == cid]
    if match.empty:
        raise IndexError(f"Cycle {cid} not found in processed dataset.")
    return match.iloc[0]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Preprocess UCI Hydraulic Systems dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()

    df = build_feature_dataset(raw_dir=args.raw_dir, processed_dir=args.processed_dir, save=True)
    print(f"Processed dataset shape: {df.shape}")
    print("Pump leakage distribution:", df["pump_leakage"].value_counts().sort_index().to_dict())
    print(f"Contiguous pump blocks: {df['pump_block_id'].nunique()}, joint blocks: {df['joint_block_id'].nunique()}")


if __name__ == "__main__":
    main()
