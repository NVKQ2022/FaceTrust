"""
Core components of FaceTrust.
"""

from .client import FaceTrust
from .config import FaceTrustConfig
from .exceptions import (
    FaceTrustError,
    ImageDecodeError,
    ModelDownloadError,
    NoFaceDetectedError,
    QualityCheckError,
    SpoofAttackError,
)
from .registry import ModelRegistry
from .types import (
    BoundingBox,
    FaceDetection,
    FacialKeypoints,
    LivenessResult,
    MatchResult,
    Point2D,
    VerificationResult,
)

__all__ = [
    "FaceTrust",
    "FaceTrustConfig",
    "ModelRegistry",
    "FaceTrustError",
    "ImageDecodeError",
    "NoFaceDetectedError",
    "SpoofAttackError",
    "QualityCheckError",
    "ModelDownloadError",
    "BoundingBox",
    "Point2D",
    "FacialKeypoints",
    "FaceDetection",
    "LivenessResult",
    "VerificationResult",
    "MatchResult",
]
