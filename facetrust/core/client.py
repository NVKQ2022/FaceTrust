"""
FaceTrust High-Level Client Facade: Unified, developer-friendly interface
for Face Detection, Anti-Spoofing, Alignment, Embedding, and Verification.
"""

import asyncio
from typing import Any, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

# Ensure built-in backends are registered
import facetrust.backends  # noqa: F401

from facetrust.backends.base import (
    BaseAligner,
    BaseAntiSpoofer,
    BaseDetector,
    BaseEmbedder,
    BaseStorage,
)
from facetrust.core.config import FaceTrustConfig
from facetrust.core.exceptions import (
    NoFaceDetectedError,
    QualityCheckError,
    SpoofAttackError,
)
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import (
    FaceDetection,
    LivenessResult,
    MatchResult,
    VerificationResult,
)
from facetrust.utils.image import ImageCodec
from facetrust.utils.quality import validate_face_quality


class FaceTrust:
    """
    Main entrypoint for the FaceTrust Biometric Verification Library.

    Usage:
        >>> auth = FaceTrust()
        >>> result = auth.verify("person1.jpg", "person2.jpg")
        >>> print(result.is_trusted, result.similarity)
    """

    def __init__(
        self,
        config: Optional[FaceTrustConfig] = None,
        detector: Optional[Union[str, BaseDetector]] = None,
        antispoof: Optional[Union[str, BaseAntiSpoofer]] = None,
        aligner: Optional[Union[str, BaseAligner]] = None,
        embedder: Optional[Union[str, BaseEmbedder]] = None,
        storage: Optional[Union[str, BaseStorage]] = None,
        **kwargs: Any,
    ):
        self.config = config or FaceTrustConfig(**kwargs)

        # Resolve model backends via Registry (supports strings or instantiated objects)
        det_target = detector if detector is not None else self.config.detector
        self.detector = ModelRegistry.create_detector(
            det_target,
            min_confidence=self.config.detection_confidence,
            cache_dir=self.config.resolved_cache_dir,
            **kwargs,
        )

        spoof_target = (
            antispoof
            if antispoof is not None
            else (self.config.antispoof if self.config.enable_liveness else None)
        )
        self.antispoofer = ModelRegistry.create_antispoof(
            spoof_target,
            threshold=self.config.liveness_threshold,
            device=self.config.device,
            device_id=self.config.device_id,
            cache_dir=self.config.resolved_cache_dir,
            **kwargs,
        )

        align_target = aligner if aligner is not None else self.config.aligner
        self.aligner = ModelRegistry.create_aligner(align_target, **kwargs)

        emb_target = embedder if embedder is not None else self.config.embedder
        self.embedder = ModelRegistry.create_embedder(
            emb_target,
            device=self.config.device,
            device_id=self.config.device_id,
            cache_dir=self.config.resolved_cache_dir,
            **kwargs,
        )

        store_target = storage if storage is not None else self.config.storage
        self.storage = ModelRegistry.create_storage(store_target, **kwargs)

    # --- Internal Pipeline Helpers ---

    def _prepare_face_tensor(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        require_liveness: bool = False,
        color_format: str = "bgr",
    ) -> Tuple[np.ndarray, Optional[LivenessResult]]:
        """Decodes image, selects primary face, checks quality & liveness, and aligns tensor."""
        img_bgr = ImageCodec.to_bgr(image, color_format=color_format)
        best_face = self.detector.detect_best(
            img_bgr, strategy=self.config.face_selection_strategy
        )
        if not best_face:
            raise NoFaceDetectedError("No face detected in the provided image.")

        validate_face_quality(
            img_bgr,
            best_face.bbox,
            min_face_size=self.config.min_face_size,
            min_blur_score=self.config.min_blur_score,
        )

        liveness: Optional[LivenessResult] = None
        if require_liveness:
            if not self.antispoofer:
                raise RuntimeError(
                    "require_liveness=True requested, but no anti-spoofer configured."
                )
            liveness = self.antispoofer.check_liveness(img_bgr, best_face.bbox)
            if not liveness.is_real:
                raise SpoofAttackError(
                    f"Spoof attack detected ({liveness.attack_type or 'spoof'}). "
                    f"Liveness confidence: {liveness.confidence:.4f} < threshold.",
                    attack_type=liveness.attack_type,
                    confidence=liveness.confidence,
                )

        aligned_crop = self.aligner.align_and_crop(img_bgr, best_face)
        tensor = self.aligner.normalize_tensor(aligned_crop)
        return tensor, liveness

    def _resolve_liveness_flags(
        self,
        check_liveness: Optional[bool],
        liveness_mode: Optional[str],
    ) -> Tuple[bool, bool]:
        """Resolves (check_image1, check_image2) booleans for 1:1 verification."""
        if check_liveness is False:
            return False, False
        if not self.antispoofer:
            return False, False
        if check_liveness is None and not self.config.enable_liveness and liveness_mode is None:
            return False, False

        mode = (liveness_mode or self.config.liveness_mode).lower()
        if mode == "none":
            return False, False
        if mode in ("probe", "probe_only"):
            return True, False
        if mode in ("reference", "reference_only"):
            return False, True
        if mode == "both":
            return True, True
        raise ValueError(
            f"Unsupported liveness_mode '{mode}'. Expected 'both', 'probe_only', 'reference_only', or 'none'."
        )

    # --- Core Pipeline Operations ---

    def detect(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        color_format: str = "bgr",
    ) -> List[FaceDetection]:
        """Detects all faces in an image."""
        img_bgr = ImageCodec.to_bgr(image, color_format=color_format)
        return self.detector.detect(img_bgr)

    def check_liveness(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        color_format: str = "bgr",
    ) -> LivenessResult:
        """Evaluates face anti-spoofing and liveness on the prominent face."""
        if not self.antispoofer:
            raise RuntimeError("Anti-spoofing is disabled in current FaceTrust configuration.")

        img_bgr = ImageCodec.to_bgr(image, color_format=color_format)
        best_face = self.detector.detect_best(
            img_bgr, strategy=self.config.face_selection_strategy
        )
        if not best_face:
            return LivenessResult(
                is_real=False,
                confidence=0.0,
                label="No Face",
                attack_type=None,
            )
        return self.antispoofer.check_liveness(img_bgr, best_face.bbox)

    def get_embedding(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        require_liveness: bool = False,
        color_format: str = "bgr",
    ) -> np.ndarray:
        """
        Extracts a normalized 512-D embedding from an image.
        Raises NoFaceDetectedError, QualityCheckError, or SpoofAttackError on failure.
        """
        tensor, _ = self._prepare_face_tensor(
            image, require_liveness=require_liveness, color_format=color_format
        )
        return self.embedder.extract(tensor, normalize=True)

    def get_embeddings_batch(
        self,
        images: List[Union[str, bytes, np.ndarray, Image.Image]],
        batch_size: int = 32,
        require_liveness: bool = False,
        color_format: str = "bgr",
    ) -> List[np.ndarray]:
        """
        Extracts normalized embeddings for a batch of images using batched tensor inference.
        """
        if not images:
            return []

        results: List[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            chunk = images[i : i + batch_size]
            tensors = [
                self._prepare_face_tensor(
                    img, require_liveness=require_liveness, color_format=color_format
                )[0]
                for img in chunk
            ]
            batch_tensor = np.concatenate(tensors, axis=0)
            extracted = self.embedder.extract(batch_tensor, normalize=True)
            if extracted.ndim == 1:
                results.append(extracted)
            else:
                results.extend(extracted[row] for row in range(extracted.shape[0]))
        return results

    def verify(
        self,
        image1: Union[str, bytes, np.ndarray, Image.Image],
        image2: Union[str, bytes, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
        check_liveness: Optional[bool] = None,
        liveness_mode: Optional[str] = None,
        color_format: str = "bgr",
    ) -> VerificationResult:
        """
        Performs 1:1 biometric face verification between two face images.

        Args:
            image1: Probe or first image.
            image2: Reference or second image (e.g., ID card photo).
            threshold: Cosine similarity acceptance threshold.
            check_liveness: Explicit toggle overriding config.enable_liveness.
            liveness_mode: Granular control: "both", "probe_only", "reference_only", or "none".
            color_format: Channel order when inputs are ndarrays ("bgr" or "rgb").
        """
        thresh = threshold if threshold is not None else self.config.similarity_threshold
        check_live1, check_live2 = self._resolve_liveness_flags(check_liveness, liveness_mode)

        img1_bgr = ImageCodec.to_bgr(image1, color_format=color_format)
        best_face1 = self.detector.detect_best(
            img1_bgr, strategy=self.config.face_selection_strategy
        )
        if not best_face1:
            return VerificationResult(
                is_match=False,
                similarity=0.0,
                threshold=thresh,
                status="REJECTED: No face detected in Image 1",
            )

        img2_bgr = ImageCodec.to_bgr(image2, color_format=color_format)
        best_face2 = self.detector.detect_best(
            img2_bgr, strategy=self.config.face_selection_strategy
        )
        if not best_face2:
            return VerificationResult(
                is_match=False,
                similarity=0.0,
                threshold=thresh,
                status="REJECTED: No face detected in Image 2",
            )

        for label, img_arr, face in (
            ("Image 1", img1_bgr, best_face1),
            ("Image 2", img2_bgr, best_face2),
        ):
            try:
                validate_face_quality(
                    img_arr,
                    face.bbox,
                    min_face_size=self.config.min_face_size,
                    min_blur_score=self.config.min_blur_score,
                )
            except QualityCheckError as exc:
                return VerificationResult(
                    is_match=False,
                    similarity=0.0,
                    threshold=thresh,
                    status=f"REJECTED: {label} failed quality check ({exc})",
                )

        # Anti-Spoofing Liveness Checks (with asymmetric mode support)
        live1: Optional[LivenessResult] = (
            self.antispoofer.check_liveness(img1_bgr, best_face1.bbox)
            if (check_live1 and self.antispoofer)
            else None
        )
        live2: Optional[LivenessResult] = (
            self.antispoofer.check_liveness(img2_bgr, best_face2.bbox)
            if (check_live2 and self.antispoofer)
            else None
        )

        spoofs = []
        if live1 and not live1.is_real:
            spoofs.append(f"Image 1 ({live1.attack_type or 'spoof'})")
        if live2 and not live2.is_real:
            spoofs.append(f"Image 2 ({live2.attack_type or 'spoof'})")

        if spoofs:
            return VerificationResult(
                is_match=False,
                similarity=0.0,
                threshold=thresh,
                status=f"REJECTED: Spoof attack detected in {', '.join(spoofs)}",
                probe_liveness=live1,
                reference_liveness=live2,
            )

        # Alignment and batched embedding extraction
        tensor1 = self.aligner.normalize_tensor(self.aligner.align_and_crop(img1_bgr, best_face1))
        tensor2 = self.aligner.normalize_tensor(self.aligner.align_and_crop(img2_bgr, best_face2))
        batch_embs = self.embedder.extract(np.concatenate([tensor1, tensor2], axis=0), normalize=True)
        emb1, emb2 = batch_embs[0], batch_embs[1]

        similarity = float(np.dot(emb1, emb2))
        is_match = bool(similarity >= thresh)
        status = "MATCH" if is_match else "MISMATCH"

        return VerificationResult(
            is_match=is_match,
            similarity=round(similarity, 4),
            threshold=thresh,
            status=status,
            probe_liveness=live1,
            reference_liveness=live2,
        )

    # --- 1:N Gallery Operations ---

    def enroll(
        self,
        identity_id: str,
        image: Union[str, bytes, np.ndarray, Image.Image],
        require_liveness: bool = True,
        color_format: str = "bgr",
    ) -> np.ndarray:
        """Enrolls an identity into the vector store."""
        emb = self.get_embedding(
            image, require_liveness=require_liveness, color_format=color_format
        )
        self.storage.enroll(identity_id, emb)
        return emb

    def identify(
        self,
        probe_image: Union[str, bytes, np.ndarray, Image.Image],
        top_k: int = 1,
        threshold: Optional[float] = None,
        check_liveness: bool = True,
        color_format: str = "bgr",
    ) -> List[MatchResult]:
        """Identifies a probe image against all enrolled gallery identities."""
        thresh = threshold if threshold is not None else self.config.similarity_threshold
        emb = self.get_embedding(
            probe_image, require_liveness=check_liveness, color_format=color_format
        )
        return self.storage.search(emb, top_k=top_k, threshold=thresh)

    # --- Async Support ---

    async def a_verify(
        self,
        image1: Union[str, bytes, np.ndarray, Image.Image],
        image2: Union[str, bytes, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
        check_liveness: Optional[bool] = None,
        liveness_mode: Optional[str] = None,
        color_format: str = "bgr",
    ) -> VerificationResult:
        """Asynchronous non-blocking face verification for web servers."""
        return await asyncio.to_thread(
            self.verify,
            image1=image1,
            image2=image2,
            threshold=threshold,
            check_liveness=check_liveness,
            liveness_mode=liveness_mode,
            color_format=color_format,
        )

    async def a_enroll(
        self,
        identity_id: str,
        image: Union[str, bytes, np.ndarray, Image.Image],
        require_liveness: bool = True,
        color_format: str = "bgr",
    ) -> np.ndarray:
        """Asynchronous non-blocking identity enrollment."""
        return await asyncio.to_thread(
            self.enroll,
            identity_id=identity_id,
            image=image,
            require_liveness=require_liveness,
            color_format=color_format,
        )

    async def a_identify(
        self,
        probe_image: Union[str, bytes, np.ndarray, Image.Image],
        top_k: int = 1,
        threshold: Optional[float] = None,
        check_liveness: bool = True,
        color_format: str = "bgr",
    ) -> List[MatchResult]:
        """Asynchronous non-blocking 1:N identity identification."""
        return await asyncio.to_thread(
            self.identify,
            probe_image=probe_image,
            top_k=top_k,
            threshold=threshold,
            check_liveness=check_liveness,
            color_format=color_format,
        )

    async def a_check_liveness(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        color_format: str = "bgr",
    ) -> LivenessResult:
        """Asynchronous non-blocking liveness evaluation."""
        return await asyncio.to_thread(
            self.check_liveness,
            image=image,
            color_format=color_format,
        )

    async def a_get_embedding(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        require_liveness: bool = False,
        color_format: str = "bgr",
    ) -> np.ndarray:
        """Asynchronous non-blocking 512-D embedding extraction."""
        return await asyncio.to_thread(
            self.get_embedding,
            image=image,
            require_liveness=require_liveness,
            color_format=color_format,
        )

    # --- Context Manager & Cleanup ---

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Releases underlying model sessions."""
        if hasattr(self.detector, "close"):
            self.detector.close()
        if self.antispoofer and hasattr(self.antispoofer, "close"):
            self.antispoofer.close()
        if hasattr(self.embedder, "close"):
            self.embedder.close()
