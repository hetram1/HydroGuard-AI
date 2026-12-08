"""Tests for leakage-free blockwise splitting, model artifacts, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import MODELS_DIR
from src.preprocessing import FEATURE_COLUMNS, load_processed_dataset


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


def test_saved_models_reproduce_reported_held_out_metrics() -> None:
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    df = load_processed_dataset()
    test_df = df[df["cycle_id"].isin(meta["test_cycle_ids"])]
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df["pump_leakage"].to_numpy(dtype=np.int64)

    rf_model = joblib.load(MODELS_DIR / "pump_rf_model.joblib")
    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)

    assert rf_proba.shape == (len(test_df), 3)
    assert np.allclose(rf_proba.sum(axis=1), 1.0)
    assert round(float(accuracy_score(y_test, rf_pred)), 4) == meta["random_forest_test_metrics"]["accuracy"]
    assert round(float(f1_score(y_test, rf_pred, average="macro")), 4) == meta["random_forest_test_metrics"]["macro_f1"]

    lr_model = joblib.load(MODELS_DIR / "pump_logreg_baseline.joblib")
    lr_pred = lr_model.predict(X_test)
    assert round(float(accuracy_score(y_test, lr_pred)), 4) == meta["logistic_regression_test_metrics"]["accuracy"]


def test_healthy_baselines_only_use_healthy_training_cycles() -> None:
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    df = load_processed_dataset()
    train_healthy_count = int(
        df[(df["cycle_id"].isin(meta["train_cycle_ids"])) & (df["pump_leakage"] == 0)].shape[0]
    )
    assert meta["healthy_baselines_by_temp_band"]["All Healthy"]["_meta"]["n_cycles"] == train_healthy_count
