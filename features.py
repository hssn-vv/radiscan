"""Shared, stateless image preprocessing and HOG extraction for RadiScan ML."""
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import skimage
from skimage.feature import hog

IMAGE_SIZE = (128, 128)
HOG_SETTINGS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
FEATURE_LENGTH = ((IMAGE_SIZE[0] // HOG_SETTINGS["pixels_per_cell"][0]
                   - HOG_SETTINGS["cells_per_block"][0] + 1)
                  * (IMAGE_SIZE[1] // HOG_SETTINGS["pixels_per_cell"][1]
                     - HOG_SETTINGS["cells_per_block"][1] + 1)
                  * HOG_SETTINGS["cells_per_block"][0]
                  * HOG_SETTINGS["cells_per_block"][1]
                  * HOG_SETTINGS["orientations"])


def feature_settings():
    """Record settings and library versions so a stale cache is not reused."""
    return {
        "schema_version": 1,
        "image_size": IMAGE_SIZE,
        "image_mode": "L",
        "resize": "Pillow BILINEAR",
        "pixel_dtype": "float32",
        "pixel_range": [0, 1],
        "hog": HOG_SETTINGS,
        "feature_dtype": "float32",
        "feature_length": FEATURE_LENGTH,
        "pillow_version": PIL.__version__,
        "numpy_version": np.__version__,
        "scikit_image_version": skimage.__version__,
    }


def preprocess_image(image_source):
    """Accept a local path or Pillow image; use identical 128 x 128 preprocessing."""
    def resize_grayscale(image):
        gray = image.convert("L")
        resized = gray.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / np.float32(255)

    try:
        if isinstance(image_source, Image.Image):
            return resize_grayscale(image_source)
        with Image.open(Path(image_source)) as image:
            return resize_grayscale(image)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot preprocess image: {exc}") from exc


def extract_hog(gray_image, visualize=False):
    """Extract fixed-length HOG features, optionally returning the HOG image."""
    array = np.asarray(gray_image, dtype=np.float32)
    if array.shape != IMAGE_SIZE or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite grayscale image of shape {IMAGE_SIZE}")
    result = hog(array, **HOG_SETTINGS, visualize=visualize, feature_vector=True,
                 channel_axis=None)
    if visualize:
        vector, hog_image = result
    else:
        vector = result
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (FEATURE_LENGTH,) or not np.isfinite(vector).all():
        raise ValueError("Unexpected or non-finite HOG feature vector")
    return (vector, hog_image) if visualize else vector


def extract_image_features(image_source):
    """Shared path/Pillow-to-vector function for train and predict code."""
    return extract_hog(preprocess_image(image_source))
