"""
Biometric Image Quality Assessment utilities: resolution, sharpness,
luminance brightness, and geometric landmark pose (yaw) gates.
"""

from typing import Dict, Optional
import cv2
import numpy as np

from facetrust.core.exceptions import QualityCheckError
from facetrust.core.types import BoundingBox, FacialKeypoints


def _extract_gray_crop(image_bgr: np.ndarray, bbox: BoundingBox) -> Optional[np.ndarray]:
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, bbox.x1), max(0, bbox.y1)
    x2, y2 = min(w, bbox.x2), min(h, bbox.y2)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def compute_sharpness(image_bgr: np.ndarray, bbox: BoundingBox) -> float:
    """Estimates face crop sharpness via variance of the Laplacian."""
    gray = _extract_gray_crop(image_bgr, bbox)
    if gray is None:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_brightness(image_bgr: np.ndarray, bbox: BoundingBox) -> float:
    """Computes mean grayscale luminance [0.0, 255.0] inside the face bounding box."""
    gray = _extract_gray_crop(image_bgr, bbox)
    if gray is None:
        return 0.0
    return float(np.mean(gray))


def compute_yaw_ratio(keypoints: FacialKeypoints) -> float:
    """
    Estimates horizontal head turn asymmetry directly from eye and nose landmarks.
    Returns 0.0 for frontal symmetry; larger values indicate stronger yaw turn.
    """
    eye_span = abs(keypoints.left_eye.x - keypoints.right_eye.x)
    if eye_span < 1.0:
        return 0.0
    eye_mid_x = (keypoints.left_eye.x + keypoints.right_eye.x) / 2.0
    return float(abs(keypoints.nose_tip.x - eye_mid_x) / (0.5 * eye_span))


def assess_face_quality(
    image_bgr: np.ndarray,
    bbox: BoundingBox,
    keypoints: Optional[FacialKeypoints] = None,
) -> Dict[str, float]:
    """Returns numeric quality diagnostics (width, height, sharpness, brightness, yaw_ratio)."""
    return {
        "width": float(bbox.width),
        "height": float(bbox.height),
        "sharpness": round(compute_sharpness(image_bgr, bbox), 2),
        "brightness": round(compute_brightness(image_bgr, bbox), 2),
        "yaw_ratio": round(compute_yaw_ratio(keypoints), 4) if keypoints else 0.0,
    }


def validate_face_quality(
    image_bgr: np.ndarray,
    bbox: BoundingBox,
    keypoints: Optional[FacialKeypoints] = None,
    min_face_size: int = 0,
    min_blur_score: float = 0.0,
    max_yaw_ratio: float = 0.0,
    min_brightness: float = 0.0,
    max_brightness: float = 255.0,
) -> None:
    """
    Validates that a detected face meets configured size, sharpness, lighting, and pose criteria.
    Raises QualityCheckError if any enabled gate fails.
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

    if min_brightness > 0.0 or max_brightness < 255.0:
        brightness = compute_brightness(image_bgr, bbox)
        if brightness < min_brightness or brightness > max_brightness:
            raise QualityCheckError(
                f"Face lighting out of range (brightness={brightness:.1f}; "
                f"expected [{min_brightness:.1f}, {max_brightness:.1f}])."
            )

    if max_yaw_ratio > 0.0 and keypoints is not None:
        yaw = compute_yaw_ratio(keypoints)
        if yaw > max_yaw_ratio:
            raise QualityCheckError(
                f"Face angle too extreme (yaw_ratio={yaw:.2f} > {max_yaw_ratio:.2f})."
            )
