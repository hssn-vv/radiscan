"""Local Phase 07 verification; uses existing images, never fits the model."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

import predict
from features import FEATURE_LENGTH
from train import sha256, snapshot

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def expect_error(action, error_type, message_part):
    try:
        action()
    except error_type as exc:
        if message_part.lower() not in str(exc).lower():
            raise AssertionError(f"Unexpected error message: {exc}") from exc
        return str(exc)
    raise AssertionError(f"Expected {error_type.__name__}")


def valid_output(result):
    return (set(result) == {"predicted_label", "predicted_class", "pneumonia_probability",
                            "normal_probability", "model_name"}
            and result["predicted_label"] in (0, 1)
            and result["predicted_class"] == predict.LABELS[result["predicted_label"]]
            and result["model_name"] == "Logistic Regression"
            and all(isinstance(result[k], float) and math.isfinite(result[k]) and 0 <= result[k] <= 1
                    for k in ("pneumonia_probability", "normal_probability"))
            and math.isclose(result["pneumonia_probability"] + result["normal_probability"], 1,
                             abs_tol=1e-8))


def main():
    # Prior evaluation hashes prove that model and evaluation inputs were not changed.
    # app.py held a placeholder then; it is only checked for changes during this run.
    evaluation = json.loads((RESULTS / "test_evaluation.json").read_text(encoding="utf-8"))
    protected = ["models/best_model.pkl", "models/model_metadata.json", "app.py",
                 "results/train_features.npz", "results/test_features.npz",
                 "results/test_predictions.csv", "results/test_evaluation.json"]
    before = {name: sha256(ROOT / name) for name in protected}
    prior = evaluation["protected_sha256_after"]
    assert all(before[name] == prior[name] for name in protected
               if name in prior and name != "app.py")
    primary_before = snapshot()

    with (RESULTS / "test_predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    # Deterministic sample: first existing test row of each actual class.
    samples = [next(row for row in rows if int(row["actual_label"]) == label) for label in (0, 1)]
    outputs = []
    checks = {}
    with np.load(RESULTS / "test_features.npz", allow_pickle=False) as cached:
        for row in samples:
            path = ROOT / row["image_path"]
            index = int(np.flatnonzero(cached["image_paths"] == row["image_path"])[0])
            vector = predict.prepare_features(path)
            assert vector.shape == (FEATURE_LENGTH,) and FEATURE_LENGTH == 8100
            assert np.array_equal(vector, cached["X"][index])
            path_result = predict.predict_xray(path)
            assert valid_output(path_result)
            relative_result = predict.predict_xray(row["image_path"])
            assert relative_result == path_result
            with Image.open(path) as opened:
                pillow_vector = predict.prepare_features(opened)
                pillow_result = predict.predict_xray(opened)
                assert np.array_equal(pillow_vector, vector)
                assert pillow_result == path_result
                # The API does not close the caller-owned object.
                opened.getpixel((0, 0))
                detached = opened.copy()
                try:
                    assert predict.predict_xray(detached) == path_result
                finally:
                    detached.close()
            assert predict.predict_xray(path) == path_result
            assert path_result["predicted_label"] == int(row["predicted_label"])
            assert math.isclose(path_result["pneumonia_probability"], float(row["pneumonia_probability"]),
                                rel_tol=1e-5, abs_tol=1e-6)
            outputs.append({"image_path": row["image_path"], "actual_label": int(row["actual_label"]),
                            "saved_test_pneumonia_probability": float(row["pneumonia_probability"]),
                            "prediction": path_result})

    checks.update(path_and_relative_path_input=True, pillow_input_and_detached_copy=True,
                  hog_dimensions_and_cached_values_identical=True, valid_labels_and_probabilities=True,
                  probability_sum_one=True, repeated_predictions_consistent=True,
                  matches_saved_test_predictions=True, caller_pillow_image_remains_open=True)
    assert predict.load_model() is predict.load_model()
    checks["model_cached"] = True
    errors = {}
    with TemporaryDirectory(prefix="radiscan-predict-") as directory:
        folder = Path(directory)
        # Synthetic format checks only; no clinical meaning and no source image edits.
        with Image.new("L", (128, 128), 100) as image:
            for suffix in (".jpg", ".jpeg", ".png"):
                path = folder / ("format_test" + suffix)
                image.save(path)
                assert valid_output(predict.predict_xray(path))
            bmp = folder / "unsupported.bmp"
            image.save(bmp)
            with Image.open(bmp) as unsupported:
                errors["unsupported_pillow"] = expect_error(lambda: predict.predict_xray(unsupported), ValueError, "unsupported image format")
        checks["jpg_jpeg_png_supported"] = True
        missing = folder / "missing.jpg"
        errors["missing_image"] = expect_error(lambda: predict.predict_xray(missing), FileNotFoundError, "Image file not found")
        corrupt = folder / "corrupt.jpg"
        corrupt.write_bytes(b"not an image")
        errors["corrupt_image"] = expect_error(lambda: predict.predict_xray(corrupt), ValueError, "Invalid or unreadable image")
        errors["unsupported_extension"] = expect_error(lambda: predict.predict_xray(bmp), ValueError, "Unsupported file extension")
        wrong_format = folder / "wrong_format.jpg"
        with Image.new("L", (64, 64)) as image:
            image.save(wrong_format, format="PNG")
        errors["mismatched_format"] = expect_error(lambda: predict.predict_xray(wrong_format), ValueError, "contents do not match")
        closed = Image.new("L", (64, 64))
        closed.close()
        errors["closed_image"] = expect_error(lambda: predict.predict_xray(closed), ValueError, "Invalid or unreadable image")
        errors["invalid_input_type"] = expect_error(lambda: predict.predict_xray(42), ValueError, "local file path or a Pillow Image")

        # Verify errors without renaming or altering the real model.
        predict.load_model.cache_clear()
        with patch.object(predict, "MODEL_PATH", folder / "missing.pkl"):
            errors["missing_model"] = expect_error(predict.load_model, FileNotFoundError, "model not found")
        predict.load_model.cache_clear()
        with patch.object(predict.joblib, "load", return_value=object()):
            errors["incompatible_model"] = expect_error(predict.load_model, RuntimeError, "Cannot load compatible")
        predict.load_model.cache_clear()
        with patch.object(predict.joblib, "load", side_effect=OSError("simulated unreadable artifact")):
            errors["unreadable_model"] = expect_error(predict.load_model, RuntimeError, "Cannot load compatible")
        predict.load_model.cache_clear()

    checks["input_and_model_errors_clear"] = True
    assert valid_output(predict.predict_xray(samples[0]["image_path"]))
    checks["real_model_restored_after_error_tests"] = True
    after = {name: sha256(ROOT / name) for name in protected}
    checks["prior_artifacts_unchanged"] = before == after
    checks["primary_dataset_metadata_unchanged"] = primary_before == snapshot()
    assert all(checks.values())
    report = {"status": "complete", "checks": checks, "sample_predictions": outputs, "errors": errors,
              "disclaimer": predict.DISCLAIMER}
    path = RESULTS / "prediction_verification.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
