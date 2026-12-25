"""Prediction with the lung-only model: find the lungs, crop to them, then HOG + PCA + Logistic Regression."""
import json
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps

import lungs
from features import extract_image_features, feature_settings
from predict import LABELS, validate_decoded_image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "lung_model.pkl"
METADATA_PATH = ROOT / "models" / "lung_model.json"


@lru_cache(maxsize=1)
def load_model():
    """Load the trusted local model written by experiments/phase13_lungs/train_lungs.py."""
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError("models/lung_model.pkl or models/lung_model.json is missing")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if (metadata["variant"] not in ("crop", "fade")
            or metadata["hog_settings"] != json.loads(json.dumps(feature_settings()))):
        raise RuntimeError("The lung model does not match this version of the code")
    return joblib.load(MODEL_PATH), metadata


class NotXray(ValueError):
    """The picture is plainly not a chest X-ray."""


def check_xray(original, gray):
    """Reject obvious non-X-rays. Limits sit well outside what 5,863 real chest X-rays measured."""
    # shortcut: catches colour, blank, noise and white pages, not other grey pictures; a trained check if that matters
    if original.mode[0] not in "IF":
        rgb = np.asarray(original.convert("RGB").resize((128, 128)), dtype=np.float64)
        if (rgb.max(2) - rgb.min(2)).mean() > 8:
            raise NotXray("It is a colour picture.")
    g = np.asarray(gray.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float64)
    if g.std() < 12:
        raise NotXray("It is almost one flat shade.")
    if (np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 2 > 0.7 * g.std():
        raise NotXray("It looks like random noise.")
    if (g >= 250).mean() > 0.25:
        raise NotXray("It is mostly pure white, like a page or screenshot.")


def upright_8bit(image):
    """Turn the picture as its EXIF tag says and return 8-bit grey; 16-bit would otherwise clip to white."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith(("I", "F")):
        values = np.asarray(image, dtype=np.float64)
        # Scaled by the brightest pixel, so 12-bit data stored in 16 bits is not left dark.
        gray = Image.fromarray((values.clip(0) * (255 / max(values.max(), 1))).round().astype(np.uint8))
    else:
        gray = image.convert("L")
    check_xray(image, gray)
    return gray


def prepare(image):
    """Return (lung picture, mask, box, found) for a decoded Pillow image."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            validate_decoded_image(image)
            _, metadata = load_model()
            image = upright_8bit(image)
            located = lungs.find_lungs(image)
            picture, box, found = lungs.lung_only(image, fade=metadata["variant"] == "fade", found_mask=located)
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError(f"Invalid or unreadable image: {exc}") from exc
    return picture, located[0], box, found


def predict_lungs(image):
    """Same result fields as predict.predict_xray, plus `lungs_found`."""
    picture, _, _, found = prepare(image)
    model, metadata = load_model()
    normal, pneumonia = model.predict_proba(extract_image_features(picture).reshape(1, -1))[0]
    label = int(pneumonia > metadata["threshold"])
    return {"predicted_label": label, "predicted_class": LABELS[label],
            "pneumonia_probability": float(pneumonia), "normal_probability": float(normal),
            "model_name": "Logistic Regression (lung area only)", "lungs_found": found}
