"""Phase 05: grouped cross-validation and final model training (training data only)."""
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from preprocessing import build_model_pipeline
from train import sha256, snapshot

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SEED = 42
N_FOLDS = 5
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
LABEL_MAPPING = {"0": "Normal", "1": "Pneumonia"}


def classifiers():
    """Fixed, CPU-friendly settings; no hyperparameter search."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                                random_state=SEED, n_jobs=2),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=2),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def load_training():
    """Load ONLY original train HOG vectors and validate manifest alignment."""
    with (RESULTS / "dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file))
    train_rows = [row for row in manifest if row["split"] == "train"]
    test_rows = [row for row in manifest if row["split"] == "test"]
    with np.load(RESULTS / "train_features.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in ("X", "y", "image_paths", "patient_ids", "file_hashes", "settings")}
    X, y = data["X"], data["y"]
    if X.shape != (800, 8100) or y.shape != (800,) or not np.isfinite(X).all():
        raise ValueError("Invalid original training HOG feature shape or values")
    if not np.array_equal(np.unique(y, return_counts=True), [[0, 1], [400, 400]]):
        raise ValueError("Training labels must contain 400 samples of each class")
    expected = {"y": [int(r["label"]) for r in train_rows],
                "image_paths": [r["image_path"] for r in train_rows],
                "patient_ids": [r["patient_id"] for r in train_rows],
                "file_hashes": [r["file_hash"] for r in train_rows]}
    if not all(np.array_equal(data[key], values) for key, values in expected.items()):
        raise ValueError("Training feature archive is not aligned with the manifest")
    if (set(data["image_paths"]) & {r["image_path"] for r in test_rows}
            or set(data["file_hashes"]) & {r["file_hash"] for r in test_rows}
            or (set(data["patient_ids"]) - {""}) & {r["patient_id"] for r in test_rows}):
        raise ValueError("Training overlaps the held-out test manifest")
    return data


def build_folds(y, patient_ids):
    """Group known patients together; unknown identities are unique sample groups."""
    groups = np.array([f"patient:{patient}" if patient else f"unknown-sample:{index}"
                       for index, patient in enumerate(patient_ids)])
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    definitions = []
    seen = []
    for number, (fit, validation) in enumerate(folds, 1):
        if (set(fit) & set(validation) or set(groups[fit]) & set(groups[validation])
                or set(y[fit]) != {0, 1} or set(y[validation]) != {0, 1}
                or len(fit) + len(validation) != len(y)):
            raise ValueError(f"Invalid group separation or class balance in fold {number}")
        seen.extend(validation.tolist())
        definitions.append({
            "fold": number, "fit_samples": len(fit), "validation_samples": len(validation),
            "fit_normal": int(np.sum(y[fit] == 0)), "fit_pneumonia": int(np.sum(y[fit] == 1)),
            "validation_normal": int(np.sum(y[validation] == 0)),
            "validation_pneumonia": int(np.sum(y[validation] == 1)),
            "fit_groups": len(set(groups[fit])), "validation_groups": len(set(groups[validation])),
            "shared_groups": 0, "validation_indices": validation.tolist(),
        })
    if sorted(seen) != list(range(len(y))):
        raise ValueError("Every training image must be validated exactly once")
    return folds, definitions, groups


def continuous_scores(pipeline, X):
    """Use continuous decision scores for SVM, positive-class probability otherwise."""
    if hasattr(pipeline, "decision_function"):
        return pipeline.decision_function(X)
    positive_index = list(pipeline.classes_).index(1)
    return pipeline.predict_proba(X)[:, positive_index]


def validation_metrics(y, predictions, scores):
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, pos_label=1, zero_division=0),
        "recall": recall_score(y, predictions, pos_label=1, zero_division=0),
        "f1": f1_score(y, predictions, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
    }


def cross_validate_models(X, y, folds, definitions, models):
    """Fit independent fold-local pipelines without optional disk caching."""
    records = []
    for number, (fit, validation) in enumerate(folds, 1):
        X_fit, y_fit = X[fit], y[fit]
        X_val, y_val = X[validation], y[validation]
        print(f"Fold {number}/{N_FOLDS}: {len(fit)} fit, {len(validation)} validation", flush=True)
        # Windows temporary cache writes failed in the first attempt. Refit each
        # pipeline independently to keep the run local and the timings comparable.
        for name, classifier in models.items():
            pipeline = build_model_pipeline(classifier)
            started = time.perf_counter()
            pipeline.fit(X_fit, y_fit)
            training_time = time.perf_counter() - started
            scaler = pipeline.named_steps["scaler"]
            pca = pipeline.named_steps["pca"]
            if not np.all(scaler.n_samples_seen_ == len(fit)) or pca.n_samples_ != len(fit):
                raise RuntimeError(f"{name}: preprocessing not fitted to fold training rows")
            if not np.allclose(scaler.mean_, X_fit.mean(axis=0, dtype=np.float64),
                               rtol=1e-10, atol=1e-12):
                raise RuntimeError(f"{name}: scaler means do not match fold training data")
            retained = float(np.sum(pca.explained_variance_ratio_, dtype=np.float64))
            if retained < 0.95:
                raise RuntimeError(f"{name}: fold PCA did not retain 95% variance")
            predictions = pipeline.predict(X_val)
            scores = continuous_scores(pipeline, X_val)
            metrics = validation_metrics(y_val, predictions, scores)
            if not np.isfinite(list(metrics.values())).all() or not np.isfinite(scores).all():
                raise RuntimeError(f"{name}: non-finite fold scores")
            counts = {k: v for k, v in definitions[number - 1].items() if k != "validation_indices"}
            records.append({
                "model_name": name, **counts, **metrics,
                "pca_components": int(pca.n_components_),
                "pca_retained_variance": retained,
                "scaler_fit_samples": int(np.max(scaler.n_samples_seen_)),
                "pca_fit_samples": int(pca.n_samples_),
                "training_time_seconds": training_time,
            })
            print(f"  {name}: F1={metrics['f1']:.4f}, AUC={metrics['roc_auc']:.4f}, "
                  f"fit={training_time:.2f}s", flush=True)
    return pd.DataFrame(records)


def compare_models(fold_results):
    """Rank by mean validation F1, then recall; use population standard deviations."""
    rows = []
    for name, group in fold_results.groupby("model_name", sort=False):
        row = {"model_name": name, "folds": len(group)}
        for metric in METRICS:
            row[f"mean_{metric}"] = float(group[metric].mean())
            row[f"std_{metric}"] = float(group[metric].std(ddof=0))
        row["training_time_seconds"] = float(group["training_time_seconds"].sum())
        rows.append(row)
    comparison = pd.DataFrame(rows).sort_values(
        ["mean_f1", "mean_recall", "model_name"], ascending=[False, False, True]).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    return comparison


def plot_comparison(comparison):
    fig, ax = plt.subplots(figsize=(11, 6))
    try:
        names = comparison["model_name"].tolist()
        positions = np.arange(len(names))
        colors = ["#196F83", "#7093B1", "#A2AFC0"]
        for offset, metric, color in zip((-0.25, 0, 0.25), ("f1", "recall", "roc_auc"), colors):
            values = comparison[f"mean_{metric}"]
            bars = ax.barh(positions + offset, values, height=0.23, color=color,
                           label={"f1": "F1", "recall": "Recall", "roc_auc": "ROC-AUC"}[metric])
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4, fontsize=9)
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.13)
        ax.set_xlabel("Mean validation score (5-fold)")
        ax.set_title("RadiScan ML | Grouped cross-validation model comparison")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
        fig.tight_layout()
        fig.savefig(RESULTS / "cv_model_comparison.png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def main():
    start = time.perf_counter()
    protected = [ROOT / name for name in ("app.py", "train.py", "features.py", "extract_features.py", "preprocessing.py", "predict.py")]
    protected.extend(RESULTS / name for name in (
        "dataset_manifest.csv", "dataset_summary.json", "train_features.npz", "test_features.npz",
        "train_pca_features.npz", "test_pca_features.npz", "preprocessing_summary.json", "pca_variance.png", "hog_examples.png"))
    protected.append(MODELS / "preprocessor.pkl")
    before = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected}
    dataset_before = snapshot()
    data = load_training()
    X, y = data["X"], data["y"]
    folds, definitions, groups = build_folds(y, data["patient_ids"])
    models = classifiers()
    print("Loaded 800 original training HOG rows; held-out features are not loaded.", flush=True)
    # Bound BLAS threads and estimator parallelism to avoid unnecessary memory pressure.
    with threadpool_limits(limits=2):
        folds_start = time.perf_counter()
        fold_results = cross_validate_models(X, y, folds, definitions, models)
        cv_seconds = time.perf_counter() - folds_start
        comparison = compare_models(fold_results)
        best_name = comparison.iloc[0]["model_name"]
        print(f"Selected {best_name} by mean validation F1, then recall.", flush=True)
        # Fresh final pipeline; no fold cache or previously fitted Phase 04 preprocessor.
        best = build_model_pipeline(models[best_name])
        final_started = time.perf_counter()
        best.fit(X, y)
        final_seconds = time.perf_counter() - final_started
        MODELS.mkdir(exist_ok=True)
        model_path = MODELS / "best_model.pkl"
        temporary = model_path.with_suffix(".tmp.pkl")
        joblib.dump(best, temporary, compress=3)
        temporary.replace(model_path)
        loaded = joblib.load(model_path)
        # Smoke-test only on training inputs. No held-out predictions or metrics.
        smoke_indices = np.r_[np.flatnonzero(y == 0)[:10], np.flatnonzero(y == 1)[:10]]
        smoke = loaded.predict(X[smoke_indices])
        smoke_scores = continuous_scores(loaded, X[smoke_indices])

    comparison_path = RESULTS / "cv_model_comparison.csv"
    folds_path = RESULTS / "cv_fold_results.csv"
    comparison.to_csv(comparison_path, index=False, float_format="%.10f")
    fold_results.to_csv(folds_path, index=False, float_format="%.10f")
    plot_comparison(comparison)
    chart_path = RESULTS / "cv_model_comparison.png"
    with Image.open(chart_path) as chart:
        chart.verify()
    metadata = {
        "model_name": best_name, "classifier_class": type(models[best_name]).__name__,
        "classifier_parameters": models[best_name].get_params(),
        "label_mapping": LABEL_MAPPING, "positive_class": 1,
        "selection": "Highest mean 5-fold validation F1; recall tie-breaker",
        "selected_cv_metrics": comparison.iloc[0].to_dict(),
        "training_samples": len(X), "training_class_counts": {"0": 400, "1": 400},
        "input_feature_count": X.shape[1], "input": "Original HOG, do not use Phase 04 PCA separately",
        "pipeline_steps": ["scaler", "pca", "classifier"],
        "pca_variance_target": 0.95, "pca_components": int(best.named_steps["pca"].n_components_),
        "pca_retained_variance": float(np.sum(best.named_steps["pca"].explained_variance_ratio_, dtype=np.float64)),
        "hog_settings": json.loads(str(data["settings"])),
        "seed": SEED, "final_training_time_seconds": round(final_seconds, 4),
        "training_feature_sha256": before["results/train_features.npz"],
        "evaluation_status": "Held-out test not evaluated",
    }
    metadata_path = MODELS / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    reread_comparison = pd.read_csv(comparison_path)
    reread_folds = pd.read_csv(folds_path)
    reread_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    after = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected}
    dataset_after = snapshot()
    numeric_metrics = [f"{kind}_{metric}" for kind in ("mean", "std") for metric in METRICS]
    checks = {
        "all_six_models_five_folds": len(comparison) == 6 and len(fold_results) == 30
                                   and set(fold_results.groupby("model_name").size()) == {5},
        "all_folds_group_disjoint": all(f["shared_groups"] == 0 for f in definitions),
        "all_folds_both_classes": all(min(f["fit_normal"], f["fit_pneumonia"],
                                          f["validation_normal"], f["validation_pneumonia"]) > 0 for f in definitions),
        "each_training_sample_validated_once": sorted(i for f in definitions for i in f["validation_indices"]) == list(range(len(X))),
        "preprocessing_fit_only_fold_training": bool((fold_results["scaler_fit_samples"] == fold_results["fit_samples"]).all()
                                                     and (fold_results["pca_fit_samples"] == fold_results["fit_samples"]).all()),
        "fold_pca_retains_95_percent": bool((fold_results["pca_retained_variance"] >= 0.95).all()),
        "metrics_finite": bool(np.isfinite(comparison[numeric_metrics].to_numpy()).all()
                               and np.isfinite(fold_results[list(METRICS)].to_numpy()).all()),
        "final_pipeline_loads": list(loaded.named_steps) == ["scaler", "pca", "classifier"],
        "final_fit_all_800": bool(np.all(loaded.named_steps["scaler"].n_samples_seen_ == 800)
                                 and loaded.named_steps["pca"].n_samples_ == 800),
        "accepts_raw_8100_hog": loaded.n_features_in_ == 8100 and smoke.shape == (20,),
        "prediction_labels_valid": set(smoke).issubset({0, 1}) and set(loaded.classes_) == {0, 1},
        "continuous_scores_finite": smoke_scores.shape == (20,) and bool(np.isfinite(smoke_scores).all()),
        "csv_and_metadata_readable": len(reread_comparison) == 6 and len(reread_folds) == 30
                                     and reread_metadata["model_name"] == best_name,
        "chart_readable": chart_path.is_file() and chart_path.stat().st_size > 0,
        "protected_files_unchanged": before == after,
        "dataset_metadata_unchanged": dataset_before == dataset_after,
    }
    checks = {key: bool(value) for key, value in checks.items()}
    summary = {
        "status": "complete" if all(checks.values()) else "verification_failed",
        "seed": SEED, "cross_validation": "StratifiedGroupKFold", "fold_count": N_FOLDS,
        "training_shape": list(X.shape), "held_out_test_evaluated": False,
        "known_patient_images": int(np.count_nonzero(data["patient_ids"] != "")),
        "distinct_known_patients": len(set(data["patient_ids"]) - {""}),
        "unknown_patient_images": int(np.count_nonzero(data["patient_ids"] == "")),
        "total_groups": len(set(groups)),
        "grouping_limitation": "Unknown identities receive unique sample groups; patient separation for those images cannot be established.",
        "fold_definitions": definitions,
        "selection_criterion": "Mean validation F1, then mean recall (pneumonia positive class)",
        "model_ranking": comparison.to_dict(orient="records"),
        "best_model": best_name, "final_model_metadata": metadata,
        "timing_note": "Sum of observed pipeline fit times per model across five folds, including independent scaler and PCA fitting. Optional disk caching is disabled after Windows cache-write warnings.",
        "cross_validation_seconds": round(cv_seconds, 2),
        "final_training_seconds": round(final_seconds, 2),
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "verification": checks,
        "protected_sha256_before": before, "protected_sha256_after": after,
        "dataset_metadata_before": dataset_before, "dataset_metadata_after": dataset_after,
        "output_bytes": {p.relative_to(ROOT).as_posix(): p.stat().st_size
                         for p in (model_path, metadata_path, comparison_path, folds_path, chart_path)},
    }
    (RESULTS / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(comparison.to_string(index=False), flush=True)
    print(json.dumps({k: summary[k] for k in ("status", "best_model", "cross_validation_seconds",
                                             "final_training_seconds", "elapsed_seconds", "verification", "output_bytes")}, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"Training verification failed: {[key for key, ok in checks.items() if not ok]}")


if __name__ == "__main__":
    main()
