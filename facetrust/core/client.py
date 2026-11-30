"""
FaceTrust High-Level Client Facade: Unified, developer-friendly interface
for Face Detection, Anti-Spoofing, Alignment, Embedding, and Verification.
"""

import asyncio
from typing import Any, List, Optional, Sequence, Tuple, Union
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
    IdentifiedFace,
    LivenessResult,
    MatchResult,
    VerificationResult,
    VideoLivenessResult,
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
        preset: Optional[str] = None,
        **kwargs: Any,
    ):
        if config is not None:
            self.config = config
        elif preset is not None:
            self.config = FaceTrustConfig.from_preset(preset, **kwargs)
        else:
            self.config = FaceTrustConfig(**kwargs)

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

    def _validate_face(self, image_bgr: np.ndarray, face: FaceDetection) -> None:
        validate_face_quality(
            image_bgr,
            face.bbox,
            keypoints=face.keypoints,
            min_face_size=self.config.min_face_size,
            min_blur_score=self.config.min_blur_score,
            max_yaw_ratio=self.config.max_yaw_ratio,
            min_brightness=self.config.min_brightness,
            max_brightness=self.config.max_brightness,
        )

    @staticmethod
    def _unpack_batch_embeddings(extracted: np.ndarray) -> List[np.ndarray]:
        if extracted.ndim == 1:
            return [extracted]
        return [extracted[row] for row in range(extracted.shape[0])]

    @staticmethod
    def _landmark_vector(face: FaceDetection) -> np.ndarray:
        kp = face.keypoints
        return np.array(
            [
                [kp.right_eye.x, kp.right_eye.y],
                [kp.left_eye.x, kp.left_eye.y],
                [kp.nose_tip.x, kp.nose_tip.y],
                [kp.mouth_center.x, kp.mouth_center.y],
            ],
            dtype=np.float32,
        )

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

        self._validate_face(img_bgr, best_face)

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
            f"Unsupported liveness_mode '{mode}'. "
            "Expected 'both', 'probe_only', 'reference_only', or 'none'."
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
            results.extend(self._unpack_batch_embeddings(extracted))
        return results

    def _extract_all_with_liveness(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        check_liveness: bool = False,
        color_format: str = "bgr",
    ) -> List[Tuple[FaceDetection, Optional[LivenessResult], Optional[np.ndarray]]]:
        """Detects all faces, evaluates optional liveness, and extracts batched embeddings."""
        img_bgr = ImageCodec.to_bgr(image, color_format=color_format)
        faces = self.detector.detect(img_bgr)
        if not faces:
            return []

        liveness_results: List[Optional[LivenessResult]] = []
        valid_indices: List[int] = []
        tensors: List[np.ndarray] = []

        for idx, face in enumerate(faces):
            live: Optional[LivenessResult] = None
            if check_liveness and self.antispoofer:
                live = self.antispoofer.check_liveness(img_bgr, face.bbox)
                if not live.is_real:
                    liveness_results.append(live)
                    continue

            liveness_results.append(live)
            aligned = self.aligner.align_and_crop(img_bgr, face)
            tensors.append(self.aligner.normalize_tensor(aligned))
            valid_indices.append(idx)

        embeddings: List[Optional[np.ndarray]] = [None] * len(faces)
        if tensors:
            batch_embs = self._unpack_batch_embeddings(
                self.embedder.extract(np.concatenate(tensors, axis=0), normalize=True)
            )
            for idx, emb in zip(valid_indices, batch_embs):
                embeddings[idx] = emb

        return list(zip(faces, liveness_results, embeddings))

    def get_all_embeddings(
        self,
        image: Union[str, bytes, np.ndarray, Image.Image],
        require_liveness: bool = False,
        color_format: str = "bgr",
    ) -> List[Tuple[FaceDetection, np.ndarray]]:
        """
        Extracts normalized embeddings for every valid face detected in a single image
        using a batched tensor inference pass.
        """
        if require_liveness and not self.antispoofer:
            raise RuntimeError(
                "require_liveness=True requested, but no anti-spoofer configured."
            )
        rows = self._extract_all_with_liveness(
            image, check_liveness=require_liveness, color_format=color_format
        )
        return [(det, emb) for det, _, emb in rows if emb is not None]

    def check_video_liveness(
        self,
        frames: Sequence[Union[str, bytes, np.ndarray, Image.Image]],
        min_real_ratio: float = 0.70,
        min_motion_score: float = 0.005,
        color_format: str = "bgr",
    ) -> VideoLivenessResult:
        """
        Evaluates multi-frame temporal liveness across a sequence of images by combining
        frame-level anti-spoofing confidence with normalized inter-frame landmark motion.
        """
        if not self.antispoofer:
            raise RuntimeError("Anti-spoofing is disabled in current FaceTrust configuration.")

        confidences: List[float] = []
        real_count = 0
        print_votes = 0
        replay_votes = 0
        motion_deltas: List[float] = []
        prev_pts: Optional[np.ndarray] = None

        for frame in frames:
            img_bgr = ImageCodec.to_bgr(frame, color_format=color_format)
            face = self.detector.detect_best(
                img_bgr, strategy=self.config.face_selection_strategy
            )
            if not face:
                continue

            live = self.antispoofer.check_liveness(img_bgr, face.bbox)
            confidences.append(live.confidence)
            if live.is_real:
                real_count += 1
            elif live.attack_type == "print":
                print_votes += 1
            else:
                replay_votes += 1

            pts = self._landmark_vector(face)
            if prev_pts is not None:
                drift = float(np.linalg.norm(pts - prev_pts, axis=1).mean())
                motion_deltas.append(drift / max(float(face.bbox.width), 1.0))
            prev_pts = pts

        evaluated = len(confidences)
        if evaluated == 0:
            return VideoLivenessResult(
                is_real=False,
                confidence=0.0,
                frames_evaluated=0,
                real_frame_ratio=0.0,
                motion_score=0.0,
                label="No Face",
                attack_type=None,
            )

        mean_conf = float(np.mean(confidences))
        real_ratio = real_count / evaluated
        motion_score = float(np.mean(motion_deltas)) if motion_deltas else 0.0

        passive_ok = (
            real_ratio >= min_real_ratio and mean_conf >= self.config.liveness_threshold
        )
        motion_ok = (
            min_motion_score <= 0.0 or evaluated < 2 or motion_score >= min_motion_score
        )

        if not passive_ok:
            attack = "print" if print_votes >= replay_votes else "replay"
            return VideoLivenessResult(
                is_real=False,
                confidence=round(mean_conf, 4),
                frames_evaluated=evaluated,
                real_frame_ratio=round(real_ratio, 4),
                motion_score=round(motion_score, 4),
                label="Spoof",
                attack_type=attack,
            )

        if not motion_ok:
            return VideoLivenessResult(
                is_real=False,
                confidence=round(mean_conf, 4),
                frames_evaluated=evaluated,
                real_frame_ratio=round(real_ratio, 4),
                motion_score=round(motion_score, 4),
                label="Spoof",
                attack_type="static_replay",
            )

        return VideoLivenessResult(
            is_real=True,
            confidence=round(mean_conf, 4),
            frames_evaluated=evaluated,
            real_frame_ratio=round(real_ratio, 4),
            motion_score=round(motion_score, 4),
            label="Real",
            attack_type=None,
        )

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

        decoded: List[Tuple[str, np.ndarray, FaceDetection]] = []
        for label, img_in in (("Image 1", image1), ("Image 2", image2)):
            img_bgr = ImageCodec.to_bgr(img_in, color_format=color_format)
            face = self.detector.detect_best(
                img_bgr, strategy=self.config.face_selection_strategy
            )
            if not face:
                return VerificationResult(
                    is_match=False,
                    similarity=0.0,
                    threshold=thresh,
                    status=f"REJECTED: No face detected in {label}",
                )
            decoded.append((label, img_bgr, face))

        for label, img_arr, face in decoded:
            try:
                self._validate_face(img_arr, face)
            except QualityCheckError as exc:
                return VerificationResult(
                    is_match=False,
                    similarity=0.0,
                    threshold=thresh,
                    status=f"REJECTED: {label} failed quality check ({exc})",
                )

        img1_bgr, best_face1 = decoded[0][1], decoded[0][2]
        img2_bgr, best_face2 = decoded[1][1], decoded[1][2]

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
        batch_embs = self.embedder.extract(
            np.concatenate([tensor1, tensor2], axis=0), normalize=True
        )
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

    def identify_all(
        self,
        probe_image: Union[str, bytes, np.ndarray, Image.Image],
        top_k: int = 1,
        threshold: Optional[float] = None,
        check_liveness: bool = True,
        color_format: str = "bgr",
    ) -> List[IdentifiedFace]:
        """
        Detects every face in a group frame, runs optional liveness per face,
        and performs batched 1:N gallery search across all real faces.
        """
        thresh = threshold if threshold is not None else self.config.similarity_threshold
        rows = self._extract_all_with_liveness(
            probe_image, check_liveness=check_liveness, color_format=color_format
        )
        return [
            IdentifiedFace(
                detection=face,
                liveness=live,
                matches=(
                    self.storage.search(emb, top_k=top_k, threshold=thresh)
                    if emb is not None
                    else []
                ),
            )
            for face, live, emb in rows
        ]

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

    async def a_identify_all(
        self,
        probe_image: Union[str, bytes, np.ndarray, Image.Image],
        top_k: int = 1,
        threshold: Optional[float] = None,
        check_liveness: bool = True,
        color_format: str = "bgr",
    ) -> List[IdentifiedFace]:
        """Asynchronous non-blocking multi-face 1:N identification."""
        return await asyncio.to_thread(
            self.identify_all,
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

    async def a_check_video_liveness(
        self,
        frames: Sequence[Union[str, bytes, np.ndarray, Image.Image]],
        min_real_ratio: float = 0.70,
        min_motion_score: float = 0.005,
        color_format: str = "bgr",
    ) -> VideoLivenessResult:
        """Asynchronous non-blocking multi-frame temporal liveness verification."""
        return await asyncio.to_thread(
            self.check_video_liveness,
            frames=frames,
            min_real_ratio=min_real_ratio,
            min_motion_score=min_motion_score,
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
        """Releases underlying model and storage sessions."""
        if hasattr(self.detector, "close"):
            self.detector.close()
        if self.antispoofer and hasattr(self.antispoofer, "close"):
            self.antispoofer.close()
        if hasattr(self.embedder, "close"):
            self.embedder.close()
        if hasattr(self.storage, "close"):
            self.storage.close()
