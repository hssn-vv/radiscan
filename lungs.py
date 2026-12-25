"""Find the two lung fields in a frontal chest X-ray with classical image processing.

No trained segmenter is used. Darkness is only used to LOCATE the lungs: each dark
region is widened to its convex hull so that cloudy (white) patches inside a lung
are kept. It can fail; `find_lungs` then says so and returns a standard lung shape.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology

SIZE = 256


def _side_mask(dark, column_range):
    """Largest plausible dark region whose centre lies in this half of the chest."""
    labels = measure.label(dark)
    best, best_score = None, 0
    for region in measure.regionprops(labels):
        row, column = region.centroid
        if not (column_range[0] <= column / SIZE < column_range[1] and 0.2 <= row / SIZE <= 0.75):
            continue
        height = region.bbox[2] - region.bbox[0]
        if region.area < 0.02 * SIZE * SIZE or height < 0.2 * SIZE:
            continue
        if region.area > best_score:
            best, best_score = labels == region.label, region.area
    return best


def find_lungs(image):
    """Return (mask of SIZE x SIZE, found). The mask covers both lungs."""
    gray = np.asarray(image.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float64) / 255
    gray = filters.gaussian(exposure.equalize_hist(gray), 1.5)
    # Only the central area sets the threshold, so black borders do not dominate it.
    centre = gray[SIZE // 8:-SIZE // 8, SIZE // 8:-SIZE // 8]
    threshold = filters.threshold_otsu(centre)
    middle = SIZE // 2
    # First use nearly the whole width. On hazy pictures the lungs can merge with
    # the dark background beside the body, so then ignore wider side margins.
    for side, offset in [(s, o) for s in (0.04, 0.12, 0.17) for o in (0.0, -0.08, 0.08, -0.16)]:
        dark = gray < threshold + offset
        dark[:int(0.06 * SIZE)] = False
        dark[int(0.92 * SIZE):] = False
        dark[:, :int(side * SIZE)] = False
        dark[:, -int(side * SIZE):] = False
        dark = morphology.opening(dark, morphology.disk(3))
        dark[:, middle - 4:middle + 4] = False  # keep the two lungs apart
        if side < 0.1:
            # Outside air touches the side or top edges; lungs do not.
            labels = measure.label(dark)
            edge = np.unique(np.r_[labels[:, int(side * SIZE)], labels[:, -int(side * SIZE) - 1],
                                   labels[int(0.06 * SIZE)]])
            dark = dark & ~np.isin(labels, edge[edge > 0])
        left, right = _side_mask(dark, (0.18, 0.5)), _side_mask(dark, (0.5, 0.82))
        if left is None and right is None:
            continue
        # A lung filled with disease may not look dark: mirror the other side.
        if left is None:
            left = right[:, ::-1]
        if right is None:
            right = left[:, ::-1]
        small, large = sorted((left.sum(), right.sum()))
        if small < 0.55 * large:
            if left.sum() < right.sum():
                left = left | right[:, ::-1]
            else:
                right = right | left[:, ::-1]
        mask = morphology.convex_hull_image(left) | morphology.convex_hull_image(right)
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        height, width = rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
        if height >= 0.4 * SIZE and width >= 0.5 * SIZE and 0.15 <= mask.mean() <= 0.6:
            return ndi.binary_dilation(mask, iterations=6), True
    return standard_lungs(), False


def standard_lungs():
    """Two ellipses where lungs usually are, used when none can be found."""
    row, column = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    return sum((((row - 0.5) / 0.35) ** 2 + ((column - c) / 0.18) ** 2 <= 1) for c in (0.3, 0.7)) > 0


def lung_box(mask, margin=0.03):
    """(left, top, right, bottom) as fractions of the picture."""
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return (max(0.0, columns[0] / SIZE - margin), max(0.0, rows[0] / SIZE - margin),
            min(1.0, (columns[-1] + 1) / SIZE + margin), min(1.0, (rows[-1] + 1) / SIZE + margin))


def lung_only(image, fade=True, found_mask=None):
    """Return (picture cropped to the lungs, box, found). `fade` greys out non-lung pixels."""
    mask, found = found_mask if found_mask is not None else find_lungs(image)
    gray = image.convert("L")
    box = lung_box(mask)
    pixels = (int(box[0] * gray.width), int(box[1] * gray.height),
              int(round(box[2] * gray.width)), int(round(box[3] * gray.height)))
    crop = gray.crop(pixels)
    if fade:
        weight = Image.fromarray((ndi.gaussian_filter(mask.astype(np.float64), 5) * 255).astype(np.uint8))
        weight = weight.resize(gray.size, Image.Resampling.BILINEAR).crop(pixels)
        flat = Image.new("L", crop.size, int(np.asarray(crop).mean()))
        crop = Image.composite(crop, flat, weight)
    return crop, box, found
