"""
Configuration settings and presets for FaceTrust client and pipeline components.
"""

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union
from pydantic import BaseModel, Field

PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "similarity_threshold": 0.38,
        "liveness_threshold": 0.55,
        "detection_confidence": 0.45,
        "face_selection_strategy": "prominent",
    },
    "balanced": {
        "similarity_threshold": 0.40,
        "liveness_threshold": 0.60,
        "detection_confidence": 0.50,
        "face_selection_strategy": "prominent",
    },
    "strict": {
        "similarity_threshold": 0.48,
        "liveness_threshold": 0.70,
        "detection_confidence": 0.60,
        "face_selection_strategy": "prominent",
        "min_face_size": 60,
        "min_blur_score": 35.0,
        "max_yaw_ratio": 0.45,
        "min_brightness": 40.0,
        "max_brightness": 230.0,
    },
    "ekyc": {
        "similarity_threshold": 0.42,
        "liveness_threshold": 0.65,
        "detection_confidence": 0.55,
        "liveness_mode": "probe_only",
        "face_selection_strategy": "largest",
        "min_face_size": 50,
        "max_yaw_ratio": 0.50,
    },
    "kiosk": {
        "similarity_threshold": 0.42,
        "liveness_threshold": 0.60,
        "detection_confidence": 0.55,
        "face_selection_strategy": "largest",
        "min_face_size": 70,
        "min_blur_score": 25.0,
    },
}


class FaceTrustConfig(BaseModel):
    """Configuration options for FaceTrust pipeline."""

    # Backend selections
    detector: str = "blazeface"
    antispoof: Optional[str] = "minifasnet"
    aligner: str = "affine_112"
    embedder: str = "arcface_mobile"
    storage: str = "memory"

    # Execution hardware
    device: str = "cpu"  # "cpu" | "cuda" | "tensorrt"
    device_id: int = 0

    # Decision thresholds
    similarity_threshold: float = Field(default=0.40, ge=-1.0, le=1.0)
    liveness_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    detection_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    enable_liveness: bool = True
    liveness_mode: Literal["both", "probe_only", "reference_only", "none"] = "both"

    # Face selection & optional quality gates (0 / 255 = disabled)
    face_selection_strategy: Literal["prominent", "largest", "confidence"] = "prominent"
    min_face_size: int = Field(default=0, ge=0)
    min_blur_score: float = Field(default=0.0, ge=0.0)
    max_yaw_ratio: float = Field(default=0.0, ge=0.0)
    min_brightness: float = Field(default=0.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=255.0, ge=0.0, le=255.0)

    # Cache directory for model weights
    cache_dir: Optional[Union[str, Path]] = None

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "FaceTrustConfig":
        """Builds a config from a preset ('fast', 'balanced', 'strict', 'ekyc', 'kiosk')."""
        key = preset.lower()
        if key not in PRESETS:
            raise ValueError(
                f"Unknown preset '{preset}'. Supported: {list(PRESETS.keys())}"
            )
        merged = {**PRESETS[key], **overrides}
        return cls(**merged)

    @property
    def resolved_cache_dir(self) -> Path:
        if self.cache_dir:
            p = Path(self.cache_dir)
        else:
            p = Path.home() / ".cache" / "facetrust" / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p
