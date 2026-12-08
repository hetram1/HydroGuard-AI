"""Unit and integration tests for dataset download, validation, alignment, and preprocessing."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.config import METADATA_COLUMNS, NUM_CYCLES, RAW_DATA_DIR, SENSOR_NAMES
from src.download_data import EXPECTED_FILES, download_dataset, verify_raw_files
from src.preprocessing import (
    FEATURE_COLUMNS,
    align_cycle_signals,
    downsample_by_block_mean,
    extract_sensor_statistics,
    load_processed_dataset,
    load_profile,
    load_sensor_matrix,
    validate_cycle_id,
)


def test_raw_files_present_and_verified() -> None:
    status = verify_raw_files(RAW_DATA_DIR)
    assert status["all_present"] is True
    assert status["present_count"] == len(EXPECTED_FILES)
    assert status["missing_files"] == []


def test_download_dataset_skips_when_already_present(tmp_path: Path) -> None:
    # Create dummy valid files to test skip behavior cleanly without network
    for fname in EXPECTED_FILES:
        (tmp_path / fname).write_text("1.0\n", encoding="utf-8")
    out = download_dataset(raw_dir=tmp_path, force=False)
    assert out == tmp_path
    assert verify_raw_files(tmp_path)["all_present"] is True


def test_download_dataset_rejects_unsafe_zip_paths(tmp_path: Path) -> None:
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    from src.download_data import _extract_archive

    with pytest.raises(ValueError, match="Unsafe zip member"):
        _extract_archive(bad_zip, tmp_path / "extract")


def test_profile_dimensions_and_block_ids() -> None:
    df_prof = load_profile(RAW_DATA_DIR)
    assert len(df_prof) == NUM_CYCLES
    assert set(df_prof["pump_leakage"].unique()) == {0, 1, 2}
    assert df_prof["pump_block_id"].nunique() == 37
    assert df_prof["joint_block_id"].nunique() == 194


def test_sensor_matrix_shapes_and_no_nans() -> None:
    for sensor_name, expected_cols in [("PS1", 6000), ("FS1", 600), ("TS1", 60), ("SE", 60)]:
        arr = load_sensor_matrix(sensor_name, RAW_DATA_DIR)
        assert arr.shape == (NUM_CYCLES, expected_cols)
        assert np.all(np.isfinite(arr))


def test_multirate_signal_alignment_and_upsampling_guard() -> None:
    df_10hz = align_cycle_signals(0, sensors=["PS1", "PS2", "FS1", "EPS1"], target_hz=10)
    assert len(df_10hz) == 600
    assert df_10hz["time_s"].iloc[0] == 0.0
    assert np.isclose(df_10hz["time_s"].iloc[-1], 59.9)

    df_1hz = align_cycle_signals(0, sensors=SENSOR_NAMES, target_hz=1)
    assert len(df_1hz) == 60
    assert list(df_1hz.columns) == ["time_s", *SENSOR_NAMES]

    with pytest.raises(ValueError, match="refusing artificial upsampling"):
        align_cycle_signals(0, sensors=["FS1"], target_hz=100)


def test_downsample_rejects_non_finite_values() -> None:
    bad = np.ones(6000)
    bad[10] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        downsample_by_block_mean(bad, source_hz=100, target_hz=10)


def test_feature_extraction_correctness_and_zero_leakage() -> None:
    df = load_processed_dataset()
    assert df.shape == (NUM_CYCLES, len(METADATA_COLUMNS) + len(FEATURE_COLUMNS))
    assert len(FEATURE_COLUMNS) == 17 * 6
    assert set(FEATURE_COLUMNS).isdisjoint(set(METADATA_COLUMNS))
    assert int(df.isna().sum().sum()) == 0

    # Verify statistical calculations on synthetic matrix of valid row count
    mat = np.tile(np.array([1.0, 2.0, 3.0]), (NUM_CYCLES, 1))
    stats = extract_sensor_statistics(mat, "TEST")
    assert np.allclose(stats["TEST_mean"], 2.0)
    assert np.allclose(stats["TEST_min"], 1.0)
    assert np.allclose(stats["TEST_max"], 3.0)
    assert np.allclose(stats["TEST_range"], 2.0)
    assert np.allclose(stats["TEST_rms"], np.sqrt((1.0 + 4.0 + 9.0) / 3.0))


@pytest.mark.parametrize("bad_id", [-1, 2205, 9999, "10", True, 1.5])
def test_invalid_cycle_ids_rejected(bad_id: object) -> None:
    with pytest.raises(ValueError):
        validate_cycle_id(bad_id)  # type: ignore[arg-type]
