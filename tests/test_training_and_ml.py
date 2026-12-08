"""Tests for leakage-free blockwise splitting, 102 vs 84 feature comparison, and training-CV selection."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import MODELS_DIR
from src.preprocessing import FEATURE_COLUMNS, PHYSICAL_FEATURE_COLUMNS, load_processed_dataset


def test_blockwise_split_has_zero_group_overlap_and_full_class_coverage() -> None:
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    df = load_processed_dataset()

    train_ids = set(meta["train_cycle_ids"])
    test_ids = set(meta["test_cycle_ids"])
    assert train_ids.isdisjoint(test_ids)
    assert len(train_ids) + len(test_ids) == len(df)

    train_blocks = set(df.loc[df["cycle_id"].isin(train_ids), "pump_block_id"])
    test_blocks = set(df.loc[df["cycle_id"].isin(test_ids), "pump_block_id"])
    assert train_blocks.isdisjoint(test_blocks), "Leakage: same pump_block_id in train and test!"

    assert set(meta["class_distribution"]["train"].keys()) == {"0", "1", "2"}
    assert set(meta["class_distribution"]["test"].keys()) == {"0", "1", "2"}
    assert set(meta["cooler_distribution"]["test"].keys()) == {"3", "20", "100"}


def test_102_vs_84_models_and_training_cv_selection() -> None:
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    comps = meta["model_comparisons"]
    assert set(comps.keys()) == {"rf_102", "logreg_102", "rf_84", "logreg_84"}
    assert len(PHYSICAL_FEATURE_COLUMNS) == 84
    assert len(FEATURE_COLUMNS) == 102

    # Confirm final model selection uses training CV macro F1 rather than held-out test metrics
    expected_winner = max(comps.keys(), key=lambda k: comps[k]["train_cv"]["macro_f1_mean"])
    assert meta["selected_model_key"] == expected_winner

    df = load_processed_dataset()
    test_df = df[df["cycle_id"].isin(meta["test_cycle_ids"])]
    y_test = test_df["pump_leakage"].to_numpy(dtype=np.int64)

    for key, info in comps.items():
        cols = FEATURE_COLUMNS if info["feature_set"] == "all_102" else PHYSICAL_FEATURE_COLUMNS
        X_test = test_df[cols].to_numpy(dtype=np.float64)
        model = joblib.load(MODELS_DIR / info["artifact_filename"])
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        assert proba.shape == (len(test_df), 3)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert round(float(accuracy_score(y_test, pred)), 4) == info["held_out_test"]["accuracy"]
        assert round(float(f1_score(y_test, pred, average="macro")), 4) == info["held_out_test"]["macro_f1"]

    selected_model = joblib.load(MODELS_DIR / meta["selected_model_artifact"])
    sel_cols = meta["selected_model_feature_columns"]
    sel_pred = selected_model.predict(test_df[sel_cols].to_numpy(dtype=np.float64))
    assert round(float(f1_score(y_test, sel_pred, average="macro")), 4) == meta["selected_model_test_metrics"]["macro_f1"]


def test_residual_leakage_audit_recorded() -> None:
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    audit = meta["residual_leakage_audit"]
    assert set(audit["models"].keys()) == {"rf_102", "logreg_102", "rf_84", "logreg_84"}
    nn = audit["nearest_neighbor_similarity_physical84"]
    assert nn["blockwise_split_median"] < nn["random_split_median"]


def test_healthy_baselines_only_use_healthy_training_cycles() -> None:
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    df = load_processed_dataset()
    train_healthy_count = int(
        df[(df["cycle_id"].isin(meta["train_cycle_ids"])) & (df["pump_leakage"] == 0)].shape[0]
    )
    assert meta["healthy_baselines_by_temp_band"]["All Healthy"]["_meta"]["n_cycles"] == train_healthy_count
