"""RadiScan ML: reusable academic prototype prediction API and CLI."""
import argparse
import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from features import FEATURE_LENGTH, extract_image_features, feature_settings

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
MODEL_NAME = "Logistic Regression"
LABELS = {0: "Normal", 1: "Pneumonia"}
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
DISCLAIMER = ("Educational prototype only. Model scores are not clinically validated "
              "disease probabilities. RadiScan ML cannot diagnose or rule out pneumonia.")


@lru_cache(maxsize=1)
def load_model():
    """Load the trusted local pipeline once per process; never fit it."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved RadiScan model not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")

    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        model = joblib.load(MODEL_PATH)
        if (not isinstance(model, Pipeline)
                or list(model.named_steps) != ["scaler", "pca", "classifier"]
                or not isinstance(model.named_steps["classifier"], LogisticRegression)
                or model.n_features_in_ != FEATURE_LENGTH
                or not np.array_equal(model.classes_, [0, 1])):
            raise ValueError("Unexpected pipeline type, input dimensions or classes")
        check_is_fitted(model)
        if (metadata["model_name"] != MODEL_NAME
                or metadata["label_mapping"] != {"0": "Normal", "1": "Pneumonia"}
                or metadata["input_feature_count"] != FEATURE_LENGTH
                or metadata["hog_settings"] != json.loads(json.dumps(feature_settings()))):
            raise ValueError("Model metadata does not match the current HOG implementation")
    except Exception as exc:
        # Only the project's trusted local artifact is loaded, never uploaded pickles.
        raise RuntimeError(f"Cannot load compatible RadiScan model: {exc}") from exc
    return model


def validate_decoded_image(image):
    """Validate a Pillow object without closing or editing the caller's image."""
    if image.format is not None and image.format not in FORMATS.values():
        raise ValueError(f"Unsupported image format: {image.format}. Use JPG, JPEG or PNG.")
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError("Only single-frame images are supported.")
    if image.width <= 0 or image.height <= 0:
        raise ValueError("Image dimensions must be positive.")
    # Decode all pixels; a truncated or closed image fails with a clear error.
    image.load()


def prepare_features(image):
    """Validate a path or Pillow image, then reuse the original HOG preprocessing."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            if isinstance(image, Image.Image):
                validate_decoded_image(image)
                vector = extract_image_features(image)
            elif isinstance(image, (str, Path)):
                path = Path(image)
                if not path.is_absolute():
                    path = ROOT / path
                if not path.is_file():
                    raise FileNotFoundError(f"Image file not found: {path}")
                extension = path.suffix.lower()
                if extension not in FORMATS:
                    raise ValueError("Unsupported file extension. Use JPG, JPEG or PNG.")
                # verify() checks the encoded file; reopen for full pixel decoding.
                with Image.open(path) as opened:
                    if opened.format != FORMATS[extension]:
                        raise ValueError("Image contents do not match its file extension.")
                    if getattr(opened, "n_frames", 1) != 1:
                        raise ValueError("Only single-frame images are supported.")
                    opened.verify()
                with Image.open(path) as opened:
                    validate_decoded_image(opened)
                    vector = extract_image_features(opened)
            else:
                raise ValueError("Image must be a local file path or a Pillow Image object.")
    except FileNotFoundError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError(f"Invalid or unreadable image: {exc}") from exc

    if vector.shape != (FEATURE_LENGTH,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected {FEATURE_LENGTH} finite HOG features.")
    return vector


def predict_xray(image):
    """Return model label and scores for a path (str/Path) or Pillow Image.

    Relative image paths are resolved from the project directory.
    Raises ValueError for invalid images, FileNotFoundError for missing files,
    and RuntimeError for incompatible models or prediction failures.
    Scores are not clinically validated probabilities.
    """
    vector = prepare_features(image)
    model = load_model()
    # The saved model already contains StandardScaler and PCA. Do not transform twice.
    try:
        X = vector.reshape(1, -1)
        label = int(model.predict(X)[0])
        probability_values = model.predict_proba(X)[0]
        scores = {int(cls): float(score) for cls, score in zip(model.classes_, probability_values)}
        if (label not in LABELS or set(scores) != {0, 1}
                or not all(np.isfinite(v) and 0 <= v <= 1 for v in scores.values())
                or not np.isclose(sum(scores.values()), 1.0)):
            raise ValueError("Unexpected class labels or invalid model scores")
    except Exception as exc:
        raise RuntimeError(f"RadiScan prediction failed: {exc}") from exc
    return {
        "predicted_label": label,
        "predicted_class": LABELS[label],
        "pneumonia_probability": scores[1],
        "normal_probability": scores[0],
        "model_name": MODEL_NAME,
    }


def main():
    parser = argparse.ArgumentParser(description=DISCLAIMER)
    parser.add_argument("--image", required=True, help="Local JPG, JPEG or PNG path")
    args = parser.parse_args()
    try:
        result = predict_xray(args.image)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    print(DISCLAIMER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
