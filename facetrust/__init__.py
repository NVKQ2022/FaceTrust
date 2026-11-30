"""
FaceTrust: Production-Grade, Modular Face Authentication with Built-in Anti-Spoofing.

Quickstart:
    >>> from facetrust import FaceTrust
    >>> auth = FaceTrust()
    >>> result = auth.verify("id.jpg", "selfie.jpg")
    >>> print(result.is_trusted, result.similarity)
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from typing import Any

try:
    __version__ = _pkg_version("facetrust")
except PackageNotFoundError:
    __version__ = "0.1.0"

from facetrust.core.config import FaceTrustConfig
from facetrust.core.exceptions import (
    FaceTrustError,
    ImageDecodeError,
    ModelDownloadError,
    NoFaceDetectedError,
    QualityCheckError,
    SpoofAttackError,
)
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import (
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

_LAZY_EXPORTS = {
    "FaceTrust": ("facetrust.core.client", "FaceTrust"),
    "LangChainVectorStoreAdapter": (
        "facetrust.backends.storage.langchain",
        "LangChainVectorStoreAdapter",
    ),
    "FaceTrustEmbeddings": ("facetrust.integrations.langchain", "FaceTrustEmbeddings"),
    "ImageCodec": ("facetrust.utils.image", "ImageCodec"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        val = getattr(import_module(module_path), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'facetrust' has no attribute '{name}'")


__all__ = [
    "__version__",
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
    "ImageCodec",
    "LangChainVectorStoreAdapter",
    "FaceTrustEmbeddings",
]
