"""Step 2 of the pipeline: Image quality check + adaptive preprocessing.

assess_quality()   -> measures blur, contrast, noise and skew of the page.
preprocess_image() -> applies ONLY the corrections that the measurements call for
                      (deskew, denoise, binarize). A clean invoice is passed through
                      untouched, so extraction accuracy on good scans cannot drop.
The thresholds below were calibrated on the Batch 1 reference invoices
(clean scans: sharpness >= 940, contrast >= 26, noise <= 1.2, skew = 0 degrees).
"""
import logging
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.config import PREPROCESSED_DIR

logger = logging.getLogger(__name__)

BLUR_MIN = 100.0         # Laplacian variance below this  -> blurry
CONTRAST_MIN = 18.0      # grey-level std-dev below this  -> low contrast
NOISE_MAX = 3.0          # mean |gray - median3x3| above  -> noisy
SKEW_MIN_DEG = 0.5       # smaller tilt is ignored
SKEW_MAX_DEG = 15.0      # larger tilt is not trusted (could be a table line, not text)
MIN_SKEW_LINES = 5       # need this many straight lines before trusting the angle


def estimate_skew(gray):
    """Estimate page tilt in degrees using the Hough transform on text/table lines.
    Returns (angle, number_of_lines_used). (0.0, 0) means 'no reliable estimate'."""
    h, w = gray.shape
    scale = 1000.0 / max(h, w) if max(h, w) > 1000 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale != 1.0 else gray
    edges = cv2.Canny(small, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=small.shape[1] // 4, maxLineGap=10)
    if lines is None:
        return 0.0, 0
    angles = [math.degrees(math.atan2(y2 - y1, x2 - x1))
              for x1, y1, x2, y2 in lines.reshape(-1, 4)]
    angles = [a for a in angles if abs(a) <= SKEW_MAX_DEG]
    if len(angles) < MIN_SKEW_LINES:
        return 0.0, len(angles)
    return float(np.median(angles)), len(angles)


def assess_quality(gray):
    """Return the measurements and the list of problems found."""
    # Sharpness is measured after stretching the contrast, otherwise a pale
    # (low-contrast) page would wrongly be reported as blurry as well.
    lo, hi = np.percentile(gray, (1, 99))
    stretched = np.clip((gray.astype(float) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
    blur = float(cv2.Laplacian(stretched, cv2.CV_64F).var())
    contrast = float(gray.std())
    noise = float(np.mean(cv2.absdiff(gray, cv2.medianBlur(gray, 3))))
    skew, n_lines = estimate_skew(gray)
    problems = []
    if blur < BLUR_MIN:
        problems.append("blurry")
    if contrast < CONTRAST_MIN:
        problems.append("low_contrast")
    if noise > NOISE_MAX:
        problems.append("noisy")
    if abs(skew) >= SKEW_MIN_DEG:
        problems.append("skewed")
    return {
        "blur": round(blur, 1), "contrast": round(contrast, 1),
        "noise": round(noise, 2), "skew_deg": round(skew, 2),
        "skew_lines": n_lines, "problems": problems,
    }


def _rotate(gray, angle):
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def preprocess_image(path):
    """Return (path_to_use_for_OCR, report).
    If no correction is needed the ORIGINAL path is returned unchanged."""
    path = Path(path)
    report = {"metrics": {}, "problems": [], "applied": [], "output": None}
    try:
        with Image.open(path) as im:
            gray = np.array(ImageOps.exif_transpose(im).convert("L"))
        q = assess_quality(gray)
        report["metrics"] = {k: q[k] for k in ("blur", "contrast", "noise", "skew_deg", "skew_lines")}
        report["problems"] = q["problems"]

        fixed = gray
        if "skewed" in q["problems"]:
            fixed = _rotate(fixed, q["skew_deg"])        # Hough angle -> rotate back
            report["applied"].append("deskew")
        if "noisy" in q["problems"]:
            fixed = cv2.medianBlur(fixed, 3)
            report["applied"].append("denoise")
        if "low_contrast" in q["problems"]:
            _, fixed = cv2.threshold(fixed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            report["applied"].append("binarize")

        if not report["applied"]:
            return path, report
        out = PREPROCESSED_DIR / f"{path.stem}_prep.png"
        Image.fromarray(fixed).save(out, "PNG")
        report["output"] = out.name
        return out, report
    except Exception:
        logger.exception("Preprocessing failed; using the unprocessed image")
        report["error"] = "preprocessing failed"
        return path, report