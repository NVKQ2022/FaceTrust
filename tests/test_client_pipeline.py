"""
End-to-end unit tests for FaceTrust client pipeline, asymmetric liveness,
quality gates, domain exceptions, true batched extraction, and async APIs.
"""

import asyncio
from typing import List
import numpy as np
import pytest

from facetrust.backends.base import BaseAntiSpoofer, BaseDetector, BaseEmbedder
from facetrust.core.client import FaceTrust
from facetrust.core.config import FaceTrustConfig
from facetrust.core.exceptions import (
    NoFaceDetectedError,
    QualityCheckError,
    SpoofAttackError,
)
from facetrust.core.types import (
    BoundingBox,
    FaceDetection,
    FacialKeypoints,
    LivenessResult,
    Point2D,
)


def _make_sample_detection(
    origin_x: int = 20, origin_y: int = 20, size: int = 100
) -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(origin_x=origin_x, origin_y=origin_y, width=size, height=size),
        confidence=0.98,
        keypoints=FacialKeypoints(
            right_eye=Point2D(x=origin_x + 30.0, y=origin_y + 35.0),
            left_eye=Point2D(x=origin_x + 70.0, y=origin_y + 35.0),
            nose_tip=Point2D(x=origin_x + 50.0, y=origin_y + 55.0),
            mouth_center=Point2D(x=origin_x + 50.0, y=origin_y + 78.0),
        ),
    )


class StubDetector(BaseDetector):
    def __init__(self, has_face: bool = True, size: int = 100):
        self.has_face = has_face
        self.size = size

    @property
    def name(self) -> str:
        return "StubDetector"

    def detect(self, image_bgr: np.ndarray) -> List[FaceDetection]:
        if not self.has_face:
            return []
        return [_make_sample_detection(size=self.size)]


class StubAntiSpoofer(BaseAntiSpoofer):
    def __init__(self, spoof_first_channel_value: int = 0):
        # Images whose pixel [0, 0, 0] == spoof_first_channel_value trigger spoof
        self.spoof_marker = spoof_first_channel_value
        self.calls = 0

    @property
    def name(self) -> str:
        return "StubAntiSpoofer"

    def check_liveness(self, image_bgr: np.ndarray, bbox: BoundingBox) -> LivenessResult:
        self.calls += 1
        if int(image_bgr[0, 0, 0]) == self.spoof_marker:
            return LivenessResult(
                is_real=False, confidence=0.12, label="Spoof", attack_type="print"
            )
        return LivenessResult(is_real=True, confidence=0.95, label="Real")


class StubEmbedder(BaseEmbedder):
    def __init__(self):
        self.batch_sizes: List[int] = []

    @property
    def name(self) -> str:
        return "StubEmbedder"

    @property
    def embedding_dim(self) -> int:
        return 512

    def extract(self, tensor_nchw: np.ndarray, normalize: bool = True) -> np.ndarray:
        if tensor_nchw.ndim == 3:
            tensor_nchw = np.expand_dims(tensor_nchw, axis=0)
        batch = tensor_nchw.shape[0]
        self.batch_sizes.append(batch)

        out = np.zeros((batch, 512), dtype=np.float32)
        for i in range(batch):
            mean_val = float(np.mean(tensor_nchw[i]))
            out[i, 0] = 1.0 if mean_val >= 0 else -1.0
        if normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.where(norms == 0, 1e-12, norms)
        return out[0] if batch == 1 else out


def _blank_img(fill: int = 200) -> np.ndarray:
    return np.full((220, 220, 3), fill, dtype=np.uint8)


def test_verify_match_and_mismatch():
    auth = FaceTrust(
        detector=StubDetector(),
        antispoof=StubAntiSpoofer(spoof_first_channel_value=10),
        embedder=StubEmbedder(),
    )
    real_img = _blank_img(200)
    different_img = _blank_img(50)

    res_match = auth.verify(real_img, real_img)
    assert res_match.is_match is True
    assert res_match.is_trusted is True
    assert res_match.similarity == pytest.approx(1.0)
    assert res_match.probe_liveness is not None and res_match.probe_liveness.is_real
    assert res_match.reference_liveness is not None and res_match.reference_liveness.is_real

    res_mismatch = auth.verify(real_img, different_img)
    assert res_mismatch.is_match is False
    assert res_mismatch.is_trusted is False
    assert res_mismatch.status == "MISMATCH"


def test_verify_asymmetric_liveness_mode():
    spoof = StubAntiSpoofer(spoof_first_channel_value=150)
    auth = FaceTrust(
        detector=StubDetector(),
        antispoof=spoof,
        embedder=StubEmbedder(),
    )
    live_selfie = _blank_img(200)
    scanned_id = _blank_img(150)  # triggers spoof if checked

    # Default "both" rejects scanned ID card
    res_both = auth.verify(live_selfie, scanned_id, liveness_mode="both")
    assert res_both.is_trusted is False
    assert "Spoof attack detected" in res_both.status

    # "probe_only" skips liveness on Image 2 (ID card) and allows legitimate verification
    spoof.calls = 0
    res_probe = auth.verify(live_selfie, scanned_id, liveness_mode="probe_only")
    assert spoof.calls == 1
    assert res_probe.is_trusted is True
    assert res_probe.probe_liveness is not None
    assert res_probe.reference_liveness is None


def test_domain_exceptions_and_quality_gates():
    auth_no_face = FaceTrust(
        detector=StubDetector(has_face=False),
        antispoof=StubAntiSpoofer(),
        embedder=StubEmbedder(),
    )
    with pytest.raises(NoFaceDetectedError):
        auth_no_face.get_embedding(_blank_img(200))

    # Backward compatibility: also a ValueError
    with pytest.raises(ValueError):
        auth_no_face.get_embedding(_blank_img(200))

    auth_spoof = FaceTrust(
        detector=StubDetector(),
        antispoof=StubAntiSpoofer(spoof_first_channel_value=10),
        embedder=StubEmbedder(),
    )
    with pytest.raises(SpoofAttackError) as exc_info:
        auth_spoof.get_embedding(_blank_img(10), require_liveness=True)
    assert exc_info.value.attack_type == "print"

    auth_quality = FaceTrust(
        config=FaceTrustConfig(min_face_size=120),
        detector=StubDetector(size=80),
        antispoof=StubAntiSpoofer(),
        embedder=StubEmbedder(),
    )
    with pytest.raises(QualityCheckError):
        auth_quality.get_embedding(_blank_img(200))

    q_verify = auth_quality.verify(_blank_img(200), _blank_img(200))
    assert q_verify.is_match is False
    assert "quality check" in q_verify.status.lower()


def test_true_batched_extraction_and_async_flow():
    embedder = StubEmbedder()
    auth = FaceTrust(
        detector=StubDetector(),
        antispoof=StubAntiSpoofer(spoof_first_channel_value=10),
        embedder=embedder,
    )

    imgs = [_blank_img(200), _blank_img(210), _blank_img(50)]
    embs = auth.get_embeddings_batch(imgs, batch_size=8)
    assert len(embs) == 3
    assert embs[0].shape == (512,)
    assert embedder.batch_sizes == [3]  # Single batched ONNX call!

    async def _run_async():
        await auth.a_enroll("alice", _blank_img(200))
        live = await auth.a_check_liveness(_blank_img(200))
        assert live.is_real is True

        matches = await auth.a_identify(_blank_img(210), top_k=1)
        assert len(matches) == 1
        assert matches[0].identity_id == "alice"

        res = await auth.a_verify(_blank_img(200), _blank_img(210))
        assert res.is_trusted is True

    asyncio.run(_run_async())
