"""Reproducible training and leakage-free evaluation for pump leakage diagnosis."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PUMP_LEAKAGE_LABELS,
    RANDOM_SEED,
    SENSOR_NAMES,
)
from src.preprocessing import FEATURE_COLUMNS, load_processed_dataset

logger = logging.getLogger(__name__)

TEMPERATURE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("Cool (<41 °C)", -np.inf, 41.0),
    ("Warm (41–50 °C)", 41.0, 50.0),
    ("Hot (>=50 °C)", 50.0, np.inf),
)

KEY_BASELINE_FEATURES: list[str] = [
    f"{sensor}_mean" for sensor in SENSOR_NAMES
] + ["FS1_std", "PS1_std", "PS2_std", "EPS1_std", "SE_std", "VS1_rms"]


def classify_temperature_band(ts1_mean: float) -> str:
    """Map measured tank oil temperature TS1_mean (°C) into an operating thermal band."""
    for label, low, high in TEMPERATURE_BANDS:
        if low <= ts1_mean < high:
            return label
    return "All Healthy"


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray, n_classes: int = 3) -> float:
    """Compute multi-class Brier score (mean squared probability error across classes)."""
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Compute classification, per-class, confusion matrix, and probability metrics."""
    labels = [0, 1, 2]
    target_names = [PUMP_LEAKAGE_LABELS[i] for i in labels]
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "multiclass_brier_score": round(multiclass_brier_score(y_true, y_proba), 4),
        "log_loss": round(float(log_loss(y_true, y_proba, labels=labels)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1_score": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in target_names
        },
    }


def build_rf_pipeline(seed: int = RANDOM_SEED) -> Pipeline:
    """Create the main Random Forest pipeline with training-only feature selection."""
    selector_estimator = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline(
        [
            ("variance_filter", VarianceThreshold(threshold=0.0)),
            ("feature_selector", SelectFromModel(selector_estimator, threshold="median")),
            ("classifier", clf),
        ]
    )


def build_logreg_pipeline(seed: int = RANDOM_SEED) -> Pipeline:
    """Create the Logistic Regression linear baseline pipeline."""
    return Pipeline(
        [
            ("variance_filter", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def compute_healthy_baselines(train_df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Compute healthy (pump_leakage == 0) baseline statistics strictly from training cycles."""
    healthy_train = train_df[train_df["pump_leakage"] == 0].copy()
    if healthy_train.empty:
        raise ValueError("No healthy cycles found in training split.")

    healthy_train["temp_band"] = healthy_train["TS1_mean"].apply(classify_temperature_band)
    baselines: dict[str, dict[str, dict[str, float]]] = {}

    def _summarize(sub_df: pd.DataFrame) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = {"_meta": {"n_cycles": int(len(sub_df))}}
        for col in KEY_BASELINE_FEATURES:
            vals = sub_df[col].to_numpy(dtype=np.float64)
            stats[col] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "p10": round(float(np.percentile(vals, 10)), 4),
                "p90": round(float(np.percentile(vals, 90)), 4),
            }
        return stats

    for band_name, _, _ in TEMPERATURE_BANDS:
        sub = healthy_train[healthy_train["temp_band"] == band_name]
        if not sub.empty:
            baselines[band_name] = _summarize(sub)
    baselines["All Healthy"] = _summarize(healthy_train)
    return baselines


def _extract_selected_features(rf_pipeline: Pipeline, all_features: list[str]) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract selected feature names and RF feature importances cleanly."""
    var_mask = rf_pipeline.named_steps["variance_filter"].get_support()
    after_var = np.array(all_features)[var_mask]
    sel_mask = rf_pipeline.named_steps["feature_selector"].get_support()
    selected = after_var[sel_mask].tolist()

    importances = rf_pipeline.named_steps["classifier"].feature_importances_
    order = np.argsort(importances)[::-1]
    ranked = [
        {"feature": selected[i], "importance": round(float(importances[i]), 5)}
        for i in order
    ]
    return selected, ranked


def _save_evaluation_plots(
    rf_metrics: dict[str, Any],
    lr_metrics: dict[str, Any],
    ranked_importances: list[dict[str, Any]],
    models_dir: Path,
) -> None:
    """Save real held-out test confusion matrices and feature importance plots."""
    class_names = ["No leakage (0)", "Weak (1)", "Severe (2)"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=130)
    for ax, title, metrics in [
        (axes[0], f"Random Forest (Acc={rf_metrics['accuracy']:.3f}, F1={rf_metrics['macro_f1']:.3f})", rf_metrics),
        (axes[1], f"Logistic Regression (Acc={lr_metrics['accuracy']:.3f}, F1={lr_metrics['macro_f1']:.3f})", lr_metrics),
    ]:
        cm = np.array(metrics["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        thresh = cm.max() / 2.0
        for r in range(3):
            for c in range(3):
                ax.text(
                    c, r, str(cm[r, c]),
                    ha="center", va="center",
                    color="white" if cm[r, c] > thresh else "black",
                    fontsize=10, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(models_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    top_n = ranked_importances[:15]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
    names = [item["feature"] for item in reversed(top_n)]
    vals = [item["importance"] for item in reversed(top_n)]
    ax.barh(names, vals, color="#1f77b4", alpha=0.85)
    ax.set_title("Top 15 Random Forest Feature Importances (Trained on Train Split Only)")
    ax.set_xlabel("Gini Importance")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(models_dir / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run blockwise train/test splitting, training, CV comparison, and save artifacts."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_processed_dataset(processed_dir=processed_dir)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = df["pump_leakage"].to_numpy(dtype=np.int64)
    groups = df["pump_block_id"].to_numpy(dtype=np.int64)

    # Outer blockwise split: group by contiguous pump-leakage blocks to eliminate cycle leakage
    outer_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(outer_splitter.split(X, y, groups))

    train_groups = set(groups[train_idx].tolist())
    test_groups = set(groups[test_idx].tolist())
    if train_groups.intersection(test_groups):
        raise RuntimeError("Data leakage detected: pump_block_id overlaps between train and test!")

    X_train, y_train, g_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Training-only 4-fold group-aware CV
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    rf_cv_acc, rf_cv_f1 = [], []
    lr_cv_acc, lr_cv_f1 = [], []
    for itr, iva in inner_cv.split(X_train, y_train, g_train):
        rf_fold = build_rf_pipeline(seed=seed)
        rf_fold.fit(X_train[itr], y_train[itr])
        rf_p = rf_fold.predict(X_train[iva])
        rf_cv_acc.append(accuracy_score(y_train[iva], rf_p))
        rf_cv_f1.append(f1_score(y_train[iva], rf_p, average="macro"))

        lr_fold = build_logreg_pipeline(seed=seed)
        lr_fold.fit(X_train[itr], y_train[itr])
        lr_p = lr_fold.predict(X_train[iva])
        lr_cv_acc.append(accuracy_score(y_train[iva], lr_p))
        lr_cv_f1.append(f1_score(y_train[iva], lr_p, average="macro"))

    # Leaky random CV comparison on training set to quantify temporal-leakage inflation
    leaky_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    leaky_accs, leaky_f1s = [], []
    for ltr, lva in leaky_cv.split(X_train, y_train):
        rf_l = build_rf_pipeline(seed=seed)
        rf_l.fit(X_train[ltr], y_train[ltr])
        lp = rf_l.predict(X_train[lva])
        leaky_accs.append(accuracy_score(y_train[lva], lp))
        leaky_f1s.append(f1_score(y_train[lva], lp, average="macro"))

    # Fit final models strictly on training split
    rf_model = build_rf_pipeline(seed=seed)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_proba = rf_model.predict_proba(X_test)
    rf_metrics = evaluate_predictions(y_test, rf_pred, rf_proba)

    lr_model = build_logreg_pipeline(seed=seed)
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_proba = lr_model.predict_proba(X_test)
    lr_metrics = evaluate_predictions(y_test, lr_pred, lr_proba)

    selected_features, ranked_importances = _extract_selected_features(rf_model, FEATURE_COLUMNS)
    healthy_baselines = compute_healthy_baselines(df.iloc[train_idx])

    joblib.dump(rf_model, models_dir / "pump_rf_model.joblib")
    joblib.dump(lr_model, models_dir / "pump_logreg_baseline.joblib")
    _save_evaluation_plots(rf_metrics, lr_metrics, ranked_importances, models_dir)

    metadata: dict[str, Any] = {
        "random_seed": seed,
        "primary_model": "RandomForestClassifier (with training-only VarianceThreshold + SelectFromModel)",
        "baseline_model": "LogisticRegression (with training-only VarianceThreshold + StandardScaler)",
        "split_strategy": (
            "Blockwise StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) "
            "grouped by contiguous pump_block_id (37 blocks) to prevent neighboring-cycle leakage."
        ),
        "feature_columns": FEATURE_COLUMNS,
        "selected_features": selected_features,
        "label_mapping": {str(k): v for k, v in PUMP_LEAKAGE_LABELS.items()},
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "train_cycle_ids": df.iloc[train_idx]["cycle_id"].astype(int).tolist(),
        "test_cycle_ids": df.iloc[test_idx]["cycle_id"].astype(int).tolist(),
        "class_distribution": {
            "train": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
            "test": {str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        },
        "cooler_distribution": {
            "train": {str(k): int(v) for k, v in zip(*np.unique(df.iloc[train_idx]["cooler_condition"], return_counts=True))},
            "test": {str(k): int(v) for k, v in zip(*np.unique(df.iloc[test_idx]["cooler_condition"], return_counts=True))},
        },
        "training_group_cv": {
            "rf_accuracy_mean": round(float(np.mean(rf_cv_acc)), 4),
            "rf_accuracy_std": round(float(np.std(rf_cv_acc)), 4),
            "rf_macro_f1_mean": round(float(np.mean(rf_cv_f1)), 4),
            "rf_macro_f1_std": round(float(np.std(rf_cv_f1)), 4),
            "logreg_accuracy_mean": round(float(np.mean(lr_cv_acc)), 4),
            "logreg_accuracy_std": round(float(np.std(lr_cv_acc)), 4),
            "logreg_macro_f1_mean": round(float(np.mean(lr_cv_f1)), 4),
            "logreg_macro_f1_std": round(float(np.std(lr_cv_f1)), 4),
        },
        "leaky_random_cv_demonstration": {
            "rf_accuracy_mean": round(float(np.mean(leaky_accs)), 4),
            "rf_macro_f1_mean": round(float(np.mean(leaky_f1s)), 4),
            "warning": "Inflated due to temporal/block leakage across adjacent cycles; not used for evaluation.",
        },
        "random_forest_test_metrics": rf_metrics,
        "logistic_regression_test_metrics": lr_metrics,
        "top_feature_importances": ranked_importances[:25],
        "healthy_baselines_by_temp_band": healthy_baselines,
        "calibration_note": (
            "Model probabilities represent class vote proportions / confidence scores rather than "
            "guaranteed calibrated probabilities of correctness; multi-class Brier score and log-loss "
            "are reported alongside accuracy and macro F1."
        ),
    }

    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Saved trained models, metadata, and evaluation plots to %s", models_dir)
    return metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train and evaluate HydroGuard pump leakage classifier.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    meta = train_and_evaluate(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        seed=args.seed,
    )
    print("Train/Test split:", meta["train_size"], "/", meta["test_size"])
    print("Random Forest Test Metrics:", json.dumps(meta["random_forest_test_metrics"], indent=2))
    print("Logistic Regression Test Metrics:", json.dumps(meta["logistic_regression_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
