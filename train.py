"""Phase 02: inspect chest X-rays and create a balanced dataset manifest."""
import argparse
import hashlib
import json
import random
import re
import stat
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "archive" / "chest_xray"
RESULTS = ROOT / "results"
SPLITS = ("train", "test", "val")
LABELS = {"NORMAL": 0, "PNEUMONIA": 1}
FORMATS = {".jpg", ".jpeg", ".png"}
COLUMNS = ["image_path", "filename", "class_name", "label", "split",
           "patient_id", "image_width", "image_height", "file_hash"]


def folders():
    """Only the six primary class folders; never traverse nested copies."""
    for split in SPLITS:
        for name, label in LABELS.items():
            folder = DATASET / split / name
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            yield split, name, label, folder


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot():
    """Compare source names, sizes and modification times before and after."""
    digest = hashlib.sha256()
    count, size = 0, 0
    for _, _, _, folder in folders():
        for path in sorted(folder.iterdir()):
            if path.is_file():
                info = path.stat()
                count += 1
                size += info.st_size
                digest.update(f"{path.relative_to(ROOT)}|{info.st_size}|{info.st_mtime_ns}\n".encode("utf-8"))
    return {"file_count": count, "bytes": size, "metadata_sha256": digest.hexdigest()}


def patient_id(filename):
    """Explicit filename person IDs only; do not invent IDs for Normal scans."""
    match = re.fullmatch(r"person(\d+)_(?:bacteria|virus)_\d+(?:_\d+)*", Path(filename).stem, re.I)
    return f"person{int(match.group(1))}" if match else ""


def normal_series(filename):
    """Conservative image-series key, not a proven patient identifier."""
    match = re.fullmatch(r"(NORMAL2-IM|IM)-(\d+)(?:-\d+)+", Path(filename).stem, re.I)
    return f"{match.group(1).upper()}-{int(match.group(2))}" if match else ""


def inspect_dataset():
    records, invalid, folder_counts = [], [], {}
    for split, name, label, folder in folders():
        counts = dict(candidate_images=0, valid_images=0, invalid_images=0,
                      ignored_hidden=0, ignored_unsupported=0, ignored_other=0)
        folder_counts[f"{split}/{name}"] = counts
        for path in sorted(folder.iterdir()):
            hidden = path.name.startswith(".") or bool(
                getattr(path.stat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN)
            if hidden:
                counts["ignored_hidden"] += 1
                continue
            if not path.is_file() or path.is_symlink():
                counts["ignored_other"] += 1
                continue
            if path.suffix.lower() not in FORMATS:
                counts["ignored_unsupported"] += 1
                continue
            counts["candidate_images"] += 1
            relative = path.relative_to(ROOT).as_posix()
            try:
                # Header/integrity check followed by a full pixel decode.
                with Image.open(path) as image:
                    if image.format not in {"JPEG", "PNG"}:
                        raise ValueError(f"Unsupported actual format: {image.format}")
                    width, height = image.size
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                digest = sha256(path)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                counts["invalid_images"] += 1
                invalid.append({"image_path": relative, "error": str(exc)})
                continue
            records.append(dict(image_path=relative, filename=path.name, class_name=name,
                                label=label, split=split, patient_id=patient_id(path.name),
                                image_width=width, image_height=height, file_hash=digest,
                                series=normal_series(path.name) if name == "NORMAL" else ""))
            counts["valid_images"] += 1
        print(f"{split}/{name}: {counts['valid_images']} valid, {counts['invalid_images']} invalid", flush=True)
    return records, invalid, folder_counts


def distribution(records):
    count = Counter((r["split"], r["class_name"]) for r in records)
    result = {}
    for split in (*SPLITS, "total"):
        values = {name: sum(count[s, name] for s in SPLITS) if split == "total"
                  else count[split, name] for name in LABELS}
        total = sum(values.values())
        result[split] = {**values, "total": total,
            "percentages": {n: round(100 * c / total, 2) if total else 0 for n, c in values.items()},
            "majority_to_minority_ratio": round(max(values.values()) / min(values.values()), 3)
            if min(values.values()) else None}
    return result


def overlap(records, field):
    values = {s: {r[field] for r in records if r["split"] == s and r[field]} for s in SPLITS}
    result = {}
    for left, right in (("train", "test"), ("train", "val"), ("test", "val")):
        shared = values[left] & values[right]
        result[f"{left}_vs_{right}"] = dict(shared_count=len(shared), shared_values=sorted(shared),
            affected_images_left=sum(r["split"] == left and r[field] in shared for r in records),
            affected_images_right=sum(r["split"] == right and r[field] in shared for r in records))
    return result


def duplicate_report(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["file_hash"]].append(row)
    duplicates = {h: rows for h, rows in groups.items() if len(rows) > 1}
    conflicts = {h for h, rows in duplicates.items() if len({r["label"] for r in rows}) > 1}
    return dict(hash_algorithm="SHA-256 of original bytes; readable images only",
                unique_hashes=len(groups), duplicate_groups=len(duplicates),
                images_in_duplicate_groups=sum(len(rows) for rows in duplicates.values()),
                extra_duplicate_images=sum(len(rows)-1 for rows in duplicates.values()),
                cross_split_duplicate_groups=sum(len({r["split"] for r in rows}) > 1 for rows in duplicates.values()),
                conflicting_label_groups=len(conflicts),
                conflicting_label_images=sum(len(groups[h]) for h in conflicts),
                conflicting_label_details=[{"file_hash": h, "paths": [r["image_path"] for r in groups[h]]}
                                           for h in sorted(conflicts)],
                split_overlaps=overlap(records, "file_hash")), conflicts


def patient_report(records):
    coverage = {}
    for split in SPLITS:
        for name in LABELS:
            rows = [r for r in records if r["split"] == split and r["class_name"] == name]
            coverage[f"{split}/{name}"] = dict(
                identified_images=sum(bool(r["patient_id"]) for r in rows),
                unknown_images=sum(not r["patient_id"] for r in rows),
                distinct_patient_ids=len({r["patient_id"] for r in rows if r["patient_id"]}),
                normal_series_identified_images=sum(bool(r["series"]) for r in rows))
    return dict(coverage=coverage, patient_id_overlaps=overlap(records, "patient_id"),
                normal_series_overlaps=overlap(records, "series"),
                limitations=["Explicit person IDs are filename-derived, not clinically verified.",
                    "Normal IM/NORMAL2-IM codes are image-series keys, not verified patient IDs; patient_id stays blank.",
                    "Unknown patient identities cannot be compared; complete patient separation is not established.",
                    "Exact file hashes cannot detect re-encoded, cropped or visually similar copies."])


def eligible_records(records, conflicts):
    """Keep test priority and remove duplicates, conflicts and identifiable overlap."""
    test = [r for r in records if r["split"] == "test"]
    held_out = {field: {r[field] for r in test if r[field]}
                for field in ("file_hash", "patient_id", "series")}
    seen, eligible, excluded = set(), [], Counter()
    for row in records:
        split = row["split"]
        if split == "val":
            continue
        key = split, row["file_hash"]
        reason = None
        if row["file_hash"] in conflicts:
            reason = "conflicting_label"
        elif split == "train" and row["file_hash"] in held_out["file_hash"]:
            reason = "exact_test_duplicate"
        elif split == "train" and row["patient_id"] in held_out["patient_id"]:
            reason = "test_patient_overlap"
        elif split == "train" and row["series"] in held_out["series"]:
            reason = "test_normal_series_overlap"
        elif key in seen:
            reason = "within_split_duplicate"
        if reason:
            excluded[f"{split}/{row['class_name']}/{reason}"] += 1
        else:
            eligible.append(row)
            seen.add(key)
    return eligible, dict(sorted(excluded.items()))


def select_balanced(records, train_per_class=400, test_per_class=100, seed=42):
    rng = random.Random(seed)
    selected, shortages = [], []
    for split, count in (("train", train_per_class), ("test", test_per_class)):
        for name in LABELS:
            pool = sorted((r for r in records if r["split"] == split and r["class_name"] == name),
                          key=lambda r: r["image_path"])
            if len(pool) < count:
                shortages.append(f"{split}/{name}: need {count}, have {len(pool)}")
            else:
                selected.extend(rng.sample(pool, count))
    if shortages:
        raise ValueError("Insufficient eligible images: " + "; ".join(shortages))
    return selected


def verify_selection(selected, train_per_class, test_per_class):
    expected = {(s, n): c for s, c in (("train", train_per_class), ("test", test_per_class)) for n in LABELS}
    checks = dict(correct_class_counts=Counter((r["split"], r["class_name"]) for r in selected) == expected,
                  unique_paths=len({r["image_path"] for r in selected}) == len(selected),
                  unique_file_hashes=len({r["file_hash"] for r in selected}) == len(selected),
                  correct_numeric_labels=all(r["label"] == LABELS[r["class_name"]] for r in selected),
                  no_validation_images=all(r["split"] != "val" for r in selected),
                  original_split_paths=True, selected_images_readable_and_unchanged=True)
    for field in ("file_hash", "patient_id", "series"):
        checks[f"no_cross_split_{field}_overlap"] = overlap(selected, field)["train_vs_test"]["shared_count"] == 0
    for row in selected:
        path = ROOT / row["image_path"]
        if path.parent != DATASET / row["split"] / row["class_name"] or path.name != row["filename"]:
            checks["original_split_paths"] = False
        try:
            with Image.open(path) as image:
                image.load()
                same_size = image.size == (row["image_width"], row["image_height"])
            if not same_size or sha256(path) != row["file_hash"]:
                checks["selected_images_readable_and_unchanged"] = False
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            checks["selected_images_readable_and_unchanged"] = False
    return checks


def prepare_dataset(train_per_class=400, test_per_class=100, seed=42):
    if min(train_per_class, test_per_class) <= 0:
        raise ValueError("Sample sizes must be positive.")
    before = snapshot()
    records, invalid, counts = inspect_dataset()
    duplicates, conflicts = duplicate_report(records)
    eligible, exclusions = eligible_records(records, conflicts)
    summary = dict(status="incomplete", dataset_root=DATASET.relative_to(ROOT).as_posix(),
        seed=seed, requested_per_class={"train": train_per_class, "test": test_per_class},
        original_folder_counts=counts, original_candidate_images=sum(c["candidate_images"] for c in counts.values()),
        valid_images=len(records), invalid_image_count=len(invalid), invalid_images=invalid,
        valid_class_distribution=distribution(records), duplicate_statistics=duplicates,
        patient_overlap_checks=patient_report(records), exclusion_counts=exclusions,
        eligible_class_distribution=distribution(eligible),
        validation_split="audited only, not sampled", original_primary_snapshot=before)
    RESULTS.mkdir(exist_ok=True)
    try:
        selected = select_balanced(eligible, train_per_class, test_per_class, seed)
        print(f"Selected {len(selected)} images. Rechecking selected files...", flush=True)
        checks = verify_selection(selected, train_per_class, test_per_class)
        checks["deterministic_sampling"] = selected == select_balanced(eligible, train_per_class, test_per_class, seed)
        after = snapshot()
        checks["primary_dataset_metadata_unchanged"] = before == after
        summary.update(verification=checks, final_primary_snapshot=after,
                       selected_class_distribution=distribution(selected), selected_image_count=len(selected),
                       selected_patient_overlap_checks=patient_report(selected))
        if not all(checks.values()):
            raise RuntimeError(f"Verification failed: {[k for k, v in checks.items() if not v]}")
        frame = pd.DataFrame(selected, columns=COLUMNS)
        manifest = RESULTS / "dataset_manifest.csv"
        frame.to_csv(manifest, index=False, encoding="utf-8")
        persisted = pd.read_csv(manifest, keep_default_na=False)
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), persisted, check_dtype=False)
        checks["manifest_roundtrip_verified"] = True
        summary["status"] = "complete"
        print(f"Saved {manifest.relative_to(ROOT)}", flush=True)
    except (ValueError, RuntimeError, AssertionError) as exc:
        summary["error"] = str(exc)
        summary["final_primary_snapshot"] = snapshot()
        raise
    finally:
        path = RESULTS / "dataset_summary.json"
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {path.relative_to(ROOT)}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-class", type=int, default=400)
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_dataset(args.train_per_class, args.test_per_class, args.seed)

