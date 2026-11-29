"""
Domain-specific exception hierarchy for FaceTrust.

Exceptions inherit from standard Python exceptions (e.g., ValueError) where
appropriate so existing callers remain backward-compatible while enabling
granular error handling in APIs and web servers.
"""

from typing import Optional


class FaceTrustError(Exception):
    """Base exception for all FaceTrust errors."""


class ImageDecodeError(FaceTrustError, ValueError):
    """Raised when an image cannot be loaded or decoded into a valid array."""


class NoFaceDetectedError(FaceTrustError, ValueError):
    """Raised when no face is found in an input image."""


class SpoofAttackError(FaceTrustError, ValueError):
    """Raised when liveness / anti-spoofing detects a presentation attack."""

    def __init__(
        self,
        message: str,
        attack_type: Optional[str] = None,
        confidence: float = 0.0,
    ):
        super().__init__(message)
        self.attack_type = attack_type
        self.confidence = confidence


class QualityCheckError(FaceTrustError, ValueError):
    """Raised when a detected face fails minimum resolution or sharpness checks."""


class ModelDownloadError(FaceTrustError, RuntimeError):
    """Raised when model weights cannot be downloaded or fail integrity verification."""
