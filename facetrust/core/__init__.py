"""
Core components of FaceTrust.
"""

from importlib import import_module
from typing import Any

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
    IdentifiedFace,
    LivenessResult,
    MatchResult,
    Point2D,
    VerificationResult,
    VideoLivenessResult,
)


def __getattr__(name: str) -> Any:
    if name == "FaceTrust":
        val = getattr(import_module("facetrust.core.client"), "FaceTrust")
        globals()["FaceTrust"] = val
        return val
    raise AttributeError(f"module 'facetrust.core' has no attribute '{name}'")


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
    "IdentifiedFace",
    "LivenessResult",
    "VideoLivenessResult",
    "VerificationResult",
    "MatchResult",
]
