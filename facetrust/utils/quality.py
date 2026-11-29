"""
Biometric Image Quality Assessment utilities (resolution & sharpness gates).
"""

import cv2
import numpy as np

from facetrust.core.exceptions import QualityCheckError
from facetrust.core.types import BoundingBox


def compute_sharpness(image_bgr: np.ndarray, bbox: BoundingBox) -> float:
    """Estimates image sharpness inside the face bounding box via Laplacian variance."""
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, bbox.x1), max(0, bbox.y1)
    x2, y2 = min(w, bbox.x2), min(h, bbox.y2)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def validate_face_quality(
    image_bgr: np.ndarray,
    bbox: BoundingBox,
    min_face_size: int = 0,
    min_blur_score: float = 0.0,
) -> None:
    """
    Validates that a detected face meets minimum size and sharpness criteria.
    Raises QualityCheckError if either gate fails.
    """
    if min_face_size > 0:
        smallest_dim = min(bbox.width, bbox.height)
        if smallest_dim < min_face_size:
            raise QualityCheckError(
                f"Detected face ({bbox.width}x{bbox.height}) is smaller than "
                f"minimum required size ({min_face_size}px)."
            )

    if min_blur_score > 0.0:
        sharpness = compute_sharpness(image_bgr, bbox)
        if sharpness < min_blur_score:
            raise QualityCheckError(
                f"Face region is too blurry (sharpness={sharpness:.2f} < {min_blur_score:.2f})."
            )
