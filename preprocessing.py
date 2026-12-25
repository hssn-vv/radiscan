"""Phase 04: fit training-only scaling and PCA, and save reusable artifacts."""
import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train import sha256, snapshot

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
VARIANCE_TARGET = 0.95
EXPECTED_SHAPES = {"train": (800, 8100), "test": (200, 8100)}
METADATA_KEYS = ("y", "image_paths", "file_hashes", "patient_ids", "settings")


def build_preprocessor(variance=VARIANCE_TARGET):
    """Return a NEW, unfitted scaler + PCA pipeline for each training fold."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=variance, svd_solver="full")),
    ])


def build_model_pipeline(classifier, variance=VARIANCE_TARGET):
    """Phase 05 helper: fit all steps inside each fold using original HOG features.

    This function only constructs a fresh unfitted pipeline; it never fits a model.
    Do not pass the globally transformed Phase 04 PCA matrices to cross-validation.
    """
    return Pipeline([
        *build_preprocessor(variance).steps,
        ("classifier", clone(classifier)),
    ])


def load_features():
    """Validate the Phase 03 archives and their alignment with the manifest."""
    with (RESULTS / "dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file))
    datasets = {}
    for split, expected_shape in EXPECTED_SHAPES.items():
        path = RESULTS / f"{split}_features.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in ("X", *METADATA_KEYS)}
        rows = [row for row in manifest if row["split"] == split]
        if data["X"].shape != expected_shape or data["y"].shape != (expected_shape[0],):
            raise ValueError(f"{split}: unexpected feature or label shape")
        if not np.isfinite(data["X"]).all() or not np.isfinite(data["y"]).all():
            raise ValueError(f"{split}: non-finite features or labels")
        expected_metadata = {
            "y": np.array([int(row["label"]) for row in rows]),
            "image_paths": np.array([row["image_path"] for row in rows]),
            "file_hashes": np.array([row["file_hash"] for row in rows]),
            "patient_ids": np.array([row["patient_id"] for row in rows]),
        }
        if not all(np.array_equal(data[key], value)
                   for key, value in expected_metadata.items()):
            raise ValueError(f"{split}: feature archive is not aligned with the manifest")
        labels, counts = np.unique(data["y"], return_counts=True)
        if not np.array_equal(labels, [0, 1]) or not np.array_equal(counts, [expected_shape[0] // 2] * 2):
            raise ValueError(f"{split}: unexpected label distribution")
        datasets[split] = data
    if not np.array_equal(datasets["train"]["settings"], datasets["test"]["settings"]):
        raise ValueError("The training and testing HOG settings differ")
    if set(datasets["train"]["file_hashes"]) & set(datasets["test"]["file_hashes"]):
        raise ValueError("Cross-split duplicate image hashes detected")
    train_ids = set(datasets["train"]["patient_ids"]) - {""}
    test_ids = set(datasets["test"]["patient_ids"]) - {""}
    if train_ids & test_ids:
        raise ValueError("Cross-split identifiable patient overlap detected")
    return datasets


def save_transformed(split, matrix, original):
    """Preserve labels, paths, source hashes, patient IDs and HOG settings."""
    path = RESULTS / f"{split}_pca_features.npz"
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, X=matrix,
                        **{key: original[key] for key in METADATA_KEYS})
    temporary.replace(path)
    return path


def verify_archive(path, matrix, original):
    with np.load(path, allow_pickle=False) as archive:
        return (np.array_equal(archive["X"], matrix)
                and np.isfinite(archive["X"]).all()
                and all(np.array_equal(archive[key], original[key]) for key in METADATA_KEYS))


def plot_variance(pca):
    """Plot cumulative explained variance using ONLY the fitted training PCA."""
    cumulative = np.cumsum(pca.explained_variance_ratio_) * 100
    components = np.arange(1, pca.n_components_ + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    try:
        ax.plot(components, cumulative, color="#176B87", linewidth=2.5,
                label="Cumulative training variance")
        ax.axhline(VARIANCE_TARGET * 100, color="#C35336", linestyle="--", label="95% target")
        ax.axvline(pca.n_components_, color="#687A86", linestyle=":")
        ax.scatter([pca.n_components_], [cumulative[-1]], color="#176B87", zorder=3)
        ax.annotate(f"{pca.n_components_} components | {cumulative[-1]:.2f}%",
                    xy=(pca.n_components_, cumulative[-1]), xytext=(-12, -30),
                    textcoords="offset points", ha="right",
                    bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#BCCBD3"})
        ax.set(title="PCA: cumulative explained variance (training only)",
               xlabel="Number of retained components", ylabel="Explained variance (%)",
               ylim=(0, 102), xlim=(1, pca.n_components_ + max(5, pca.n_components_ * 0.03)))
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(RESULTS / "pca_variance.png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def main():
    started = time.perf_counter()
    protected_paths = [
        RESULTS / "train_features.npz", RESULTS / "test_features.npz",
        RESULTS / "dataset_manifest.csv", RESULTS / "dataset_summary.json",
        ROOT / "app.py", ROOT / "features.py", ROOT / "extract_features.py", ROOT / "train.py",
    ]
    before_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected_paths}
    dataset_before = snapshot()
    data = load_features()
    X_train = data["train"]["X"]
    X_test = data["test"]["X"]
    print(f"Validated original HOG matrices: {X_train.shape}, {X_test.shape}", flush=True)

    # Pipeline.fit sees only X_train; scaler and PCA are never fitted to X_test.
    preprocessor = build_preprocessor()
    fit_started = time.perf_counter()
    print("Fitting StandardScaler and 95% PCA on 800 training rows only...", flush=True)
    preprocessor.fit(X_train)
    fit_seconds = time.perf_counter() - fit_started
    scaler = preprocessor.named_steps["scaler"]
    pca = preprocessor.named_steps["pca"]
    train_pca = preprocessor.transform(X_train)
    test_pca = preprocessor.transform(X_test)
    retained_variance = float(np.sum(pca.explained_variance_ratio_, dtype=np.float64))
    print(f"Retained {pca.n_components_} components, {retained_variance:.6%} training variance.", flush=True)

    MODELS.mkdir(exist_ok=True)
    pipeline_path = MODELS / "preprocessor.pkl"
    temporary = pipeline_path.with_suffix(".tmp.pkl")
    joblib.dump(preprocessor, temporary, compress=3)
    temporary.replace(pipeline_path)
    paths = {
        "train": save_transformed("train", train_pca, data["train"]),
        "test": save_transformed("test", test_pca, data["test"]),
    }
    plot_variance(pca)
    figure_path = RESULTS / "pca_variance.png"
    with Image.open(figure_path) as figure:
        figure.verify()

    # Only load the locally generated, trusted pipeline artifact.
    loaded = joblib.load(pipeline_path)
    fresh = build_preprocessor()
    after_hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected_paths}
    dataset_after = snapshot()
    checks = {
        "input_shapes_and_manifest_alignment": True,
        "scaler_fitted_on_800_training_rows": bool(np.all(scaler.n_samples_seen_ == 800)),
        "scaler_means_match_training_only": bool(np.allclose(scaler.mean_, X_train.mean(axis=0, dtype=np.float64), rtol=1e-10, atol=1e-12)),
        "pca_fitted_on_800_training_rows": pca.n_samples_ == 800,
        "retained_training_variance_at_least_95_percent": retained_variance >= VARIANCE_TARGET,
        "matching_pca_dimensions": train_pca.shape == (800, pca.n_components_) and test_pca.shape == (200, pca.n_components_),
        "finite_transformed_features": bool(np.isfinite(train_pca).all() and np.isfinite(test_pca).all()),
        "saved_pipeline_loaded_successfully": isinstance(loaded, Pipeline),
        "repeated_training_transformation_consistent": bool(np.allclose(loaded.transform(X_train), train_pca, rtol=1e-6, atol=1e-6)),
        "repeated_testing_transformation_consistent": bool(np.allclose(loaded.transform(X_test), test_pca, rtol=1e-6, atol=1e-6)),
        "saved_training_alignment_and_values": verify_archive(paths["train"], train_pca, data["train"]),
        "saved_testing_alignment_and_values": verify_archive(paths["test"], test_pca, data["test"]),
        "fresh_preprocessor_is_unfitted": not hasattr(fresh.named_steps["scaler"], "mean_") and not hasattr(fresh.named_steps["pca"], "components_"),
        "protected_files_unchanged": before_hashes == after_hashes,
        "primary_dataset_metadata_unchanged": dataset_before == dataset_after,
        "variance_plot_generated": figure_path.is_file() and figure_path.stat().st_size > 0,
    }
    checks = {key: bool(value) for key, value in checks.items()}
    summary = {
        "status": "complete" if all(checks.values()) else "verification_failed",
        "original_shapes": {s: list(d["X"].shape) for s, d in data.items()},
        "label_shapes": {s: list(d["y"].shape) for s, d in data.items()},
        "pca_variance_target": VARIANCE_TARGET,
        "pca_components": int(pca.n_components_),
        "retained_training_variance": retained_variance,
        "retained_training_variance_percent": retained_variance * 100,
        "transformed_shapes": {"train": list(train_pca.shape), "test": list(test_pca.shape)},
        "transformed_dtype": str(train_pca.dtype),
        "feature_reduction_percent": (1 - pca.n_components_ / X_train.shape[1]) * 100,
        "fit_seconds": round(fit_seconds, 2),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "scaler_fit_sample_count": int(np.max(scaler.n_samples_seen_)),
        "pca_fit_sample_count": int(pca.n_samples_),
        "verification": checks,
        "protected_sha256_before": before_hashes,
        "protected_sha256_after": after_hashes,
        "dataset_metadata_before": dataset_before,
        "dataset_metadata_after": dataset_after,
        "output_bytes": {p.relative_to(ROOT).as_posix(): p.stat().st_size
                         for p in [pipeline_path, *paths.values(), figure_path]},
        "cross_validation_note": "Use original HOG features and build_model_pipeline(classifier). "
                                 "Each fold must independently fit its own scaler and PCA. "
                                 "Never use the global Phase 04 PCA matrices for model-selection CV.",
    }
    (RESULTS / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in
                      ("protected_sha256_before", "protected_sha256_after",
                       "dataset_metadata_before", "dataset_metadata_after")}, indent=2), flush=True)
    if not all(checks.values()):
        raise RuntimeError(f"Phase 04 checks failed: {[k for k, v in checks.items() if not v]}")


if __name__ == "__main__":
    main()
