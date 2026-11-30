"""
FaceTrust: Production-Grade, Modular Face Authentication with Built-in Anti-Spoofing.

Quickstart:
    >>> from facetrust import FaceTrust
    >>> auth = FaceTrust()
    >>> result = auth.verify("id.jpg", "selfie.jpg")
    >>> print(result.is_trusted, result.similarity)
"""

__version__ = "0.1.0"

from facetrust.core.client import FaceTrust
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
from facetrust.backends.storage.langchain import LangChainVectorStoreAdapter
from facetrust.integrations.langchain import FaceTrustEmbeddings
from facetrust.utils.image import ImageCodec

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
