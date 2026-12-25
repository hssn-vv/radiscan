"""Phase 03: extract and cache HOG features from the verified manifest."""
import csv
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from features import (FEATURE_LENGTH, IMAGE_SIZE, feature_settings,
                      preprocess_image, extract_hog, extract_image_features)
from train import snapshot, sha256

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "dataset_manifest.csv"
LABELS = {"NORMAL": 0, "PNEUMONIA": 1}
EXPECTED = {("train", "NORMAL"): 400, ("train", "PNEUMONIA"): 400,
            ("test", "NORMAL"): 100, ("test", "PNEUMONIA"): 100}
REQUIRED_COLUMNS = {"image_path", "filename", "class_name", "label", "split",
                    "patient_id", "image_width", "image_height", "file_hash"}


def load_manifest():
    """Read manifest in original order and verify the selected source identities."""
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("The verified dataset manifest is missing required columns.")
        rows = list(reader)
    if Counter((r["split"], r["class_name"]) for r in rows) != EXPECTED:
        raise ValueError("Manifest does not contain the expected 800/200 balanced split.")
    if len({r["image_path"] for r in rows}) != len(rows) or len({r["file_hash"] for r in rows}) != len(rows):
        raise ValueError("Manifest contains repeated paths or hashes.")
    patient_sets = {split: {r["patient_id"] for r in rows if r["split"] == split and r["patient_id"]}
                    for split in ("train", "test")}
    if patient_sets["train"] & patient_sets["test"]:
        raise ValueError("Identifiable patients overlap between train and test.")
    for row in rows:
        path = Path(row["image_path"])
        expected_parent = Path("archive") / "chest_xray" / row["split"] / row["class_name"]
        if path.is_absolute() or path.parent != expected_parent or path.name != row["filename"]:
            raise ValueError(f"Unexpected manifest path: {path}")
        source = (ROOT / path).resolve()
        if not source.is_relative_to((ROOT / expected_parent).resolve()):
            raise ValueError(f"Image escapes the original split directory: {path}")
        if int(row["label"]) != LABELS[row["class_name"]]:
            raise ValueError(f"Incorrect manifest label: {path}")
        try:
            actual_hash = sha256(source)
        except OSError as exc:
            raise ValueError(f"Cannot read source image {path}: {exc}") from exc
        if actual_hash != row["file_hash"]:
            raise ValueError(f"Source image changed since Phase 02: {path}. Re-audit before extracting.")
    return rows


def metadata_arrays(rows):
    """Metadata is stored in exactly the same row order as each feature matrix."""
    return {
        "y": np.array([int(r["label"]) for r in rows], dtype=np.int64),
        "image_paths": np.array([r["image_path"] for r in rows]),
        "file_hashes": np.array([r["file_hash"] for r in rows]),
        "patient_ids": np.array([r["patient_id"] for r in rows]),
        "settings": np.array(json.dumps(feature_settings(), sort_keys=True)),
    }


def read_cache(path, rows):
    """Accept only archives with current settings, correct metadata and finite data."""
    if not path.is_file():
        return None
    expected = metadata_arrays(rows)
    try:
        with np.load(path, allow_pickle=False) as data:
            if not all(key in data and np.array_equal(data[key], value)
                       for key, value in expected.items()):
                return None
            features = data["X"]
            if (features.shape != (len(rows), FEATURE_LENGTH)
                    or features.dtype != np.float32
                    or not np.isfinite(features).all()):
                return None
            return features
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None


def extract_split(split, rows):
    path = RESULTS / f"{split}_features.npz"
    cached = read_cache(path, rows)
    if cached is not None:
        print(f"{split}: reused validated cache {cached.shape}", flush=True)
        return cached, True
    matrix = np.empty((len(rows), FEATURE_LENGTH), dtype=np.float32)
    for index, row in enumerate(rows):
        matrix[index] = extract_image_features(ROOT / row["image_path"])
        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print(f"{split}: extracted {index + 1}/{len(rows)} images", flush=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, X=matrix, **metadata_arrays(rows))
    temporary.replace(path)
    saved = read_cache(path, rows)
    if saved is None or not np.array_equal(matrix, saved):
        raise RuntimeError(f"Saved feature archive failed verification: {path}")
    return saved, False


def save_examples(train_rows):
    """One example per class, from training images only."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    try:
        for index, (class_name, label) in enumerate(LABELS.items()):
            row = next(r for r in train_rows if int(r["label"]) == label)
            path = ROOT / row["image_path"]
            with Image.open(path) as source:
                original = np.asarray(source.convert("RGB"))
            gray = preprocess_image(path)
            _, hog_image = extract_hog(gray, visualize=True)
            for ax, pixels, title in zip(
                    axes[index], (original, gray, hog_image),
                    ("Original image", "Grayscale 128 x 128", "HOG visualization")):
                ax.imshow(pixels, cmap="gray")
                ax.set_title(title)
                ax.axis("off")
            axes[index, 0].set_title(f"{class_name} - Original image")
        fig.suptitle("RadiScan ML: Training image preprocessing and HOG")
        fig.tight_layout(pad=1.2, h_pad=2.2, rect=(0, 0, 1, 0.94))
        fig.savefig(RESULTS / "hog_examples.png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def verify_determinism(matrix, rows):
    """Recompute a representative sample from both classes and compare exactly."""
    for label in LABELS.values():
        index = next(i for i, r in enumerate(rows) if int(r["label"]) == label)
        file = ROOT / rows[index]["image_path"]
        first = extract_image_features(file)
        second = extract_image_features(file)
        if not np.array_equal(first, second) or not np.array_equal(first, matrix[index]):
            return False
    return True


def main():
    started = time.perf_counter()
    before = snapshot()
    manifest_before = sha256(MANIFEST)
    rows = load_manifest()
    print("Verified 1,000 original source hashes against the manifest.", flush=True)
    splits = {split: [r for r in rows if r["split"] == split] for split in ("train", "test")}
    matrices, hits = {}, {}
    for split, records in splits.items():
        matrices[split], hits[split] = extract_split(split, records)
    save_examples(splits["train"])
    visual_path = RESULTS / "hog_examples.png"
    with Image.open(visual_path) as visual:
        visual.verify()
    # Re-hash selected sources and compare primary metadata at end.
    rows_after = load_manifest()
    checks = {
        "expected_shapes": matrices["train"].shape == (800, FEATURE_LENGTH)
                           and matrices["test"].shape == (200, FEATURE_LENGTH),
        "matching_feature_dimensions": matrices["train"].shape[1] == matrices["test"].shape[1],
        "all_features_finite": all(np.isfinite(matrix).all() for matrix in matrices.values()),
        "labels_paths_hashes_order_match_manifest": all(
            read_cache(RESULTS / f"{split}_features.npz", records) is not None
            for split, records in splits.items()),
        "deterministic_examples_both_classes_both_splits": all(
            verify_determinism(matrices[split], records) for split, records in splits.items()),
        "manifest_unchanged": sha256(MANIFEST) == manifest_before and rows == rows_after,
        "primary_dataset_metadata_unchanged": before == snapshot(),
        "visualization_generated": visual_path.is_file() and visual_path.stat().st_size > 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Feature verification failed: {checks}")
    print(json.dumps({
        "status": "complete", "image_size": IMAGE_SIZE,
        "feature_settings": feature_settings(),
        "shapes": {s: list(m.shape) for s, m in matrices.items()},
        "cache_hits": hits, "verification": checks,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "output_bytes": {p.name: p.stat().st_size for p in
                         [RESULTS / "train_features.npz", RESULTS / "test_features.npz", visual_path]},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()


