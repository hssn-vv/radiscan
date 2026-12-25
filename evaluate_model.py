"""Phase 06: evaluate the fixed selected pipeline on held-out test features only."""
import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.linear_model import LogisticRegression

from train import sha256, snapshot

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
LABELS = {"0": "Normal", "1": "Pneumonia"}
METRIC_NAMES = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall / sensitivity",
    "specificity": "Specificity", "f1": "F1-score", "roc_auc": "ROC-AUC",
}
COMPARISON_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def load_test_features(metadata):
    """Read the original held-out HOG cache, checking its manifest row order."""
    with (RESULTS / "dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file))
    train_rows = [row for row in manifest if row["split"] == "train"]
    test_rows = [row for row in manifest if row["split"] == "test"]
    with np.load(RESULTS / "test_features.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in ("X", "y", "image_paths", "file_hashes", "patient_ids", "settings")}
    X, y = data["X"], data["y"]
    if X.shape != (200, 8100) or y.shape != (200,) or not np.isfinite(X).all():
        raise ValueError("Expected finite original held-out HOG matrices of shape (200, 8100)")
    labels, counts = np.unique(y, return_counts=True)
    if not np.array_equal(labels, [0, 1]) or not np.array_equal(counts, [100, 100]):
        raise ValueError("Held-out labels must contain 100 images per class")
    expected = {"y": [int(row["label"]) for row in test_rows],
                "image_paths": [row["image_path"] for row in test_rows],
                "file_hashes": [row["file_hash"] for row in test_rows],
                "patient_ids": [row["patient_id"] for row in test_rows]}
    if not all(np.array_equal(data[key], value) for key, value in expected.items()):
        raise ValueError("Test features do not match verified manifest order and labels")
    if json.loads(str(data["settings"])) != metadata["hog_settings"]:
        raise ValueError("Held-out HOG settings differ from model metadata")
    if (set(data["image_paths"]) & {r["image_path"] for r in train_rows}
            or set(data["file_hashes"]) & {r["file_hash"] for r in train_rows}
            or (set(data["patient_ids"]) - {""}) & {r["patient_id"] for r in train_rows}):
        raise ValueError("Held-out manifest overlaps training by path, hash or known patient ID")
    return data


def calculate_metrics(y, predicted, probabilities):
    """Positive class is Pneumonia. Confusion matrix rows actual, columns predicted."""
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, predicted, pos_label=1, zero_division=0)),
        "specificity": tn / (tn + fp),
        "f1": float(f1_score(y, predicted, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }
    return metrics, matrix, {"true_negatives": tn, "false_positives": fp,
                             "false_negatives": fn, "true_positives": tp}


def plot_confusion(matrix):
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    vmin=0, linewidths=1, square=True, ax=ax,
                    xticklabels=["Normal (0)", "Pneumonia (1)"],
                    yticklabels=["Normal (0)", "Pneumonia (1)"])
        ax.set(title="Logistic Regression | Held-out confusion matrix",
               xlabel="Predicted label", ylabel="Actual label")
        ax.tick_params(axis="y", rotation=0)
        fig.tight_layout()
        fig.savefig(RESULTS / "test_confusion_matrix.png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_roc(y, probabilities, auc):
    fpr, tpr, _ = roc_curve(y, probabilities, pos_label=1)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    try:
        ax.plot(fpr, tpr, color="#176B87", linewidth=2.5, label=f"Logistic Regression (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], "--", color="#888888", label="Random ranking (AUC = 0.5)")
        ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="False positive rate (1 - specificity)",
               ylabel="True positive rate (sensitivity)", title="ROC curve | Held-out test")
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(RESULTS / "test_roc_curve.png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_metrics(metrics):
    names = list(METRIC_NAMES.values())
    values = [metrics[key] * 100 for key in METRIC_NAMES]
    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        bars = ax.barh(names, values, color="#176B87", height=0.58)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=5)
        ax.invert_yaxis()
        ax.set(xlim=(0, 110), xlabel="Score (%)", title="Logistic Regression | Held-out test metrics")
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(RESULTS / "test_metrics.png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def compare_validation(metrics, metadata):
    comparison = pd.read_csv(RESULTS / "cv_model_comparison.csv")
    selected = comparison[comparison["model_name"] == metadata["model_name"]]
    if len(selected) != 1 or int(selected.iloc[0]["rank"]) != 1:
        raise ValueError("Selected model is not the top-ranked Phase 05 model")
    row = selected.iloc[0]
    records = []
    for key in COMPARISON_METRICS:
        mean_cv = float(row[f"mean_{key}"])
        if not np.isclose(mean_cv, metadata["selected_cv_metrics"][f"mean_{key}"], atol=1e-9):
            raise ValueError(f"Cross-validation metric mismatch: {key}")
        records.append({"metric": key, "mean_cv": mean_cv, "test": metrics[key],
                        "difference": metrics[key] - mean_cv,
                        "difference_percentage_points": 100 * (metrics[key] - mean_cv)})
    return pd.DataFrame(records)


def academic_analysis(metrics, counts, comparison, unknown_patients):
    """Interpret held-out results without medical advice or clinical claims."""
    tn, fp = counts["true_negatives"], counts["false_positives"]
    fn, tp = counts["false_negatives"], counts["true_positives"]
    return {
        "confusion_matrix_interpretation": f"Of 100 Normal images, {tn} were correctly labelled Normal and {fp} were labelled Pneumonia. Of 100 Pneumonia images, {tp} were correctly labelled Pneumonia and {fn} were labelled Normal.",
        "false_positive_implications": f"{fp} Normal-labelled images were incorrectly marked Pneumonia. A false positive can create an unnecessary alert; predictions are not a clinical diagnosis.",
        "false_negative_implications": f"{fn} Pneumonia-labelled images were incorrectly marked Normal. A false negative means the prototype missed a dataset-positive case; a negative prediction must not rule out illness.",
        "precision_recall_tradeoff": f"Precision is {metrics['precision']:.2%}, and sensitivity is {metrics['recall']:.2%}. Precision describes the fraction of predicted positives that are dataset-positive; sensitivity describes the fraction of dataset-positive images detected. The default decision threshold is unchanged.",
        "roc_auc_interpretation": f"ROC-AUC {metrics['roc_auc']:.4f} measures ranking discrimination across thresholds, not probability calibration or accuracy.",
        "validation_vs_test": "Mean grouped CV uses five training subsets, whereas held-out testing uses a final pipeline fitted on all 800 training images and a different 200-image sample. Differences can reflect sample variation, unknown patient identities, and the larger final training set; the data do not establish their cause. No model or threshold changes were made using test results.",
        "dataset_limitations": "The test sample is a balanced, relatively small subset of one dataset; its class proportions and imaging distributions need not represent clinical practice. Exact byte hashes do not detect all near-duplicates or re-encoded images. Results do not demonstrate external generalization.",
        "unknown_patient_identity": f"{unknown_patients} test images have unknown patient IDs. Known IDs do not overlap training, but complete patient-level separation cannot be verified.",
        "clinical_limitations": "Educational prototype only. The probability scores are uncalibrated for clinical use and not clinically validated. Do not use this model to diagnose or exclude pneumonia or make treatment decisions.",
    }


def main():
    started = time.perf_counter()
    protected = [ROOT / name for name in ("app.py", "train.py", "train_models.py", "features.py",
                                           "extract_features.py", "preprocessing.py", "predict.py")]
    protected.extend(RESULTS / name for name in (
        "dataset_manifest.csv", "dataset_summary.json", "train_features.npz", "test_features.npz",
        "train_pca_features.npz", "test_pca_features.npz", "preprocessing_summary.json",
        "cv_model_comparison.csv", "cv_fold_results.csv", "training_summary.json",
        "cv_model_comparison.png", "pca_variance.png", "hog_examples.png"))
    protected.extend(MODELS / name for name in ("best_model.pkl", "model_metadata.json", "preprocessor.pkl"))
    before = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected}
    dataset_before = snapshot()
    metadata = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    training = json.loads((RESULTS / "training_summary.json").read_text(encoding="utf-8"))
    if (metadata["model_name"] != "Logistic Regression" or metadata["label_mapping"] != LABELS
            or metadata["positive_class"] != 1 or training["status"] != "complete"
            or training["best_model"] != metadata["model_name"]):
        raise ValueError("Unexpected selected model or label mapping")
    if metadata["training_feature_sha256"] != before["results/train_features.npz"]:
        raise ValueError("Training feature archive changed since model fitting")
    data = load_test_features(metadata)
    X, y = data["X"], data["y"]
    model = joblib.load(MODELS / "best_model.pkl")  # Trusted locally generated artifact.
    if (list(model.named_steps) != ["scaler", "pca", "classifier"]
            or not isinstance(model.named_steps["classifier"], LogisticRegression)
            or model.n_features_in_ != 8100 or not np.array_equal(model.classes_, [0, 1])
            or not np.all(model.named_steps["scaler"].n_samples_seen_ == 800)
            or model.named_steps["pca"].n_samples_ != 800):
        raise ValueError("Saved pipeline, class labels or training sample count mismatch")

    # No fitting or separate preprocessing: the saved pipeline accepts original HOG.
    predicted = model.predict(X)
    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(X)[:, positive_index]
    metrics, matrix, counts = calculate_metrics(y, predicted, probabilities)
    comparison = compare_validation(metrics, metadata)
    predictions = pd.DataFrame({"image_path": data["image_paths"], "actual_label": y,
                                "predicted_label": predicted,
                                "pneumonia_probability": probabilities,
                                "correct_prediction": predicted == y})
    predictions_path = RESULTS / "test_predictions.csv"
    comparison_path = RESULTS / "validation_vs_test.csv"
    predictions.to_csv(predictions_path, index=False, float_format="%.12g")
    comparison.to_csv(comparison_path, index=False, float_format="%.10f")
    plot_confusion(matrix)
    plot_roc(y, probabilities, metrics["roc_auc"])
    plot_metrics(metrics)
    charts = [RESULTS / file for file in ("test_confusion_matrix.png", "test_roc_curve.png", "test_metrics.png")]
    for chart in charts:
        with Image.open(chart) as image:
            image.verify()

    persisted = pd.read_csv(predictions_path)
    persisted_comparison = pd.read_csv(comparison_path)
    after = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected}
    dataset_after = snapshot()
    checks = {
        "exactly_200_test_predictions": predicted.shape == (200,) and len(persisted) == 200,
        "label_mapping_valid": set(predicted).issubset({0, 1}) and set(y) == {0, 1},
        "confusion_matrix_total_200": matrix.sum() == 200 and np.array_equal(matrix.sum(axis=1), [100, 100]),
        "all_metrics_finite": np.isfinite(list(metrics.values())).all(),
        "probabilities_valid": probabilities.shape == (200,) and np.isfinite(probabilities).all()
                               and np.all((probabilities >= 0) & (probabilities <= 1)),
        "prediction_csv_order_and_values": np.array_equal(persisted["image_path"], data["image_paths"])
              and np.array_equal(persisted["actual_label"], y)
              and np.array_equal(persisted["predicted_label"], predicted)
              and np.allclose(persisted["pneumonia_probability"], probabilities, rtol=1e-10, atol=1e-12)
              and np.array_equal(persisted["correct_prediction"], predicted == y),
        "comparison_csv_readable": len(persisted_comparison) == 5 and set(persisted_comparison["metric"]) == set(COMPARISON_METRICS)
              and np.isfinite(persisted_comparison[["mean_cv", "test", "difference", "difference_percentage_points"]].to_numpy()).all(),
        "chart_files_readable": all(p.is_file() and p.stat().st_size > 0 for p in charts),
        "model_unchanged": before["models/best_model.pkl"] == after["models/best_model.pkl"],
        "feature_caches_unchanged": all(before[f"results/{s}_features.npz"] == after[f"results/{s}_features.npz"] for s in ("train", "test")),
        "app_unchanged": before["app.py"] == after["app.py"],
        "all_prior_artifacts_unchanged": before == after,
        "original_dataset_metadata_unchanged": dataset_before == dataset_after,
    }
    checks = {key: bool(value) for key, value in checks.items()}
    # Use JSON-compatible Python float/int values throughout.
    unknown_patients = int(np.count_nonzero(data["patient_ids"] == ""))
    report = {
        "status": "complete" if all(checks.values()) else "verification_failed",
        "model_name": metadata["model_name"], "model_sha256": before["models/best_model.pkl"],
        "evaluation_split": "held-out test", "classification_threshold": "unchanged saved pipeline default",
        "test_shape": list(X.shape), "test_count": len(y), "class_counts": {"0": 100, "1": 100},
        "label_mapping": LABELS, "positive_class": 1,
        "metrics": {**metrics, "sensitivity": metrics["recall"]},
        "confusion_matrix": matrix.tolist(), "confusion_counts": counts,
        "correct_predictions": int(np.count_nonzero(predicted == y)),
        "incorrect_predictions": int(np.count_nonzero(predicted != y)),
        "validation_vs_test": comparison.to_dict(orient="records"),
        "unknown_patient_images": unknown_patients, "known_patient_images": len(y) - unknown_patients,
        "academic_analysis": academic_analysis(metrics, counts, comparison, unknown_patients),
        "model_retrained_or_tuned": False,
        "verification": checks, "protected_sha256_before": before, "protected_sha256_after": after,
        "dataset_metadata_before": dataset_before, "dataset_metadata_after": dataset_after,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "output_bytes": {p.relative_to(ROOT).as_posix(): p.stat().st_size for p in [predictions_path, comparison_path, *charts]},
    }
    report_path = RESULTS / "test_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
    if loaded_report["metrics"] != report["metrics"]:
        raise RuntimeError("Evaluation JSON round-trip failed")
    print(json.dumps({k: report[k] for k in ("status", "test_shape", "metrics", "confusion_counts",
                                             "correct_predictions", "incorrect_predictions", "validation_vs_test",
                                             "elapsed_seconds", "verification", "output_bytes")}, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"Evaluation verification failed: {[key for key, ok in checks.items() if not ok]}")


if __name__ == "__main__":
    main()
