"""Which parts of an X-ray drive the model's pneumonia score (occlusion test).

A patch of the image is hidden, the model is asked again, and the fall in its score
is recorded for that patch position. This shows what influenced the model. It does
NOT show where disease is. The test is run with two kinds of patch (flat grey and
blur); if they disagree about the strongest spot, the location is unreliable.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

from skimage.segmentation import find_boundaries

from features import extract_hog, preprocess_image
from lung_predict import load_model, prepare, upright_8bit

PATCH, STRIDE = 24, 8


def influence_grids(gray):
    """Score drop for every patch position, one grid per patch type."""
    steps = range(0, gray.shape[0] - PATCH + 1, STRIDE)
    original = extract_hog(gray)
    grids = []
    for fill in (np.full_like(gray, gray.mean()), gaussian_filter(gray, 6)):
        variants = [original]
        for y in steps:
            for x in steps:
                hidden = gray.copy()
                hidden[y:y + PATCH, x:x + PATCH] = fill[y:y + PATCH, x:x + PATCH]
                variants.append(extract_hog(hidden))
        # Log-odds, not probability: probabilities near 1.0 barely move.
        scores = load_model()[0].decision_function(np.stack(variants))
        grids.append((scores[0] - scores[1:]).reshape(len(steps), len(steps)))
    return grids


def outline(picture, mask):
    """Draw the found lung area in green."""
    edge = Image.fromarray((find_boundaries(mask) * 255).astype(np.uint8)).resize(picture.size, Image.Resampling.BILINEAR)
    edge = edge.point(lambda v: 255 if v > 60 else 0)
    return Image.composite(Image.new("RGB", picture.size, (40, 230, 120)), picture, edge)


def highlight(image, explain=True, max_side=900):
    """Return (picture, stable). Green: lung area. With `explain`, red tint and yellow circle too."""
    image = upright_8bit(image)
    base = image.convert("RGB")
    base.thumbnail((max_side, max_side))
    cropped, mask, box, _ = prepare(image)
    if not explain:
        return outline(base, mask), True
    pixels = (int(box[0] * base.width), int(box[1] * base.height),
              int(round(box[2] * base.width)), int(round(box[3] * base.height)))
    region = base.crop(pixels)
    gray = preprocess_image(cropped)
    grid, check = influence_grids(gray)
    if grid.max() <= 0:
        return outline(base, mask), False
    size = gray.shape[0]
    top, left = np.unravel_index(grid.argmax(), grid.shape)
    other_top, other_left = np.unravel_index(check.argmax(), check.shape)
    stable = bool(max(abs(top - other_top), abs(left - other_left)) * STRIDE <= PATCH / 2)
    # Grid values sit at patch centres; interpolate between them for the tint.
    axis = np.clip((np.arange(size) - PATCH / 2) / STRIDE, 0, grid.shape[0] - 1)
    heat = map_coordinates(np.clip(grid, 0, None) / grid.max(), np.meshgrid(axis, axis, indexing="ij"), order=1)
    tint = Image.fromarray((heat * 140).astype(np.uint8)).resize(region.size, Image.Resampling.BILINEAR)
    region = Image.composite(Image.new("RGB", region.size, (255, 40, 40)), region, tint)
    sx, sy = region.width / size, region.height / size
    ImageDraw.Draw(region).ellipse(
        (left * STRIDE * sx, top * STRIDE * sy,
         (left * STRIDE + PATCH) * sx - 1, (top * STRIDE + PATCH) * sy - 1),
        outline=(255, 230, 0), width=max(3, base.width // 200))
    base.paste(region, pixels[:2])
    return outline(base, mask), stable
