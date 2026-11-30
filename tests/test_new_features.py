"""
Tests for config presets, landmark pose & lighting quality gates,
multi-face group identification, multi-frame video liveness, and benchmarks.
"""

import asyncio
import os
from pathlib import Path
import subprocess
import sys
from typing import List
import numpy as np
import pytest

from facetrust.backends.base import BaseAntiSpoofer, BaseDetector, BaseEmbedder
from facetrust.core.client import FaceTrust
from facetrust.core.config import FaceTrustConfig
from facetrust.core.exceptions import QualityCheckError
from facetrust.core.types import (
    BoundingBox,
    FaceDetection,
    FacialKeypoints,
    LivenessResult,
    Point2D,
)
from facetrust.utils.benchmark import (
    benchmark_latency,
    evaluate_liveness,
    evaluate_pairs,
)
from facetrust.utils.quality import (
    assess_face_quality,
    compute_brightness,
    compute_yaw_ratio,
    validate_face_quality,
)


def _det(x: int, y: int, size: int = 80, nose_dx: float = 0.0) -> FaceDetection:
    return FaceDetection(
        bbox=BoundingBox(origin_x=x, origin_y=y, width=size, height=size),
        confidence=0.98,
        keypoints=FacialKeypoints(
            right_eye=Point2D(x=x + 20.0, y=y + 25.0),
            left_eye=Point2D(x=x + 60.0, y=y + 25.0),
            nose_tip=Point2D(x=x + 40.0 + nose_dx, y=y + 45.0),
            mouth_center=Point2D(x=x + 40.0, y=y + 62.0),
        ),
    )


class GroupStubDetector(BaseDetector):
    def __init__(self, frame_detections: List[List[FaceDetection]] = None):
        self.frames = frame_detections or [[_det(10, 10), _det(110, 10)]]
        self._idx = 0

    @property
    def name(self) -> str:
        return "GroupStub"

    def detect(self, image_bgr: np.ndarray) -> List[FaceDetection]:
        item = self.frames[self._idx % len(self.frames)]
        self._idx += 1
        return item


class RegionAntiSpoofer(BaseAntiSpoofer):
    """Treats pixel region [bbox.y1, bbox.x1] == 20 as spoof, everything else real."""

    @property
    def name(self) -> str:
        return "RegionAntiSpoofer"

    def check_liveness(self, image_bgr: np.ndarray, bbox: BoundingBox) -> LivenessResult:
        marker = int(image_bgr[bbox.y1, bbox.x1, 0])
        if marker == 20:
            return LivenessResult(
                is_real=False, confidence=0.10, label="Spoof", attack_type="print"
            )
        return LivenessResult(is_real=True, confidence=0.94, label="Real")


class RegionEmbedder(BaseEmbedder):
    def __init__(self):
        self.batch_calls: List[int] = []

    @property
    def name(self) -> str:
        return "RegionEmbedder"

    @property
    def embedding_dim(self) -> int:
        return 512

    def extract(self, tensor_nchw: np.ndarray, normalize: bool = True) -> np.ndarray:
        if tensor_nchw.ndim == 3:
            tensor_nchw = np.expand_dims(tensor_nchw, axis=0)
        batch = tensor_nchw.shape[0]
        self.batch_calls.append(batch)
        out = np.zeros((batch, 512), dtype=np.float32)
        for i in range(batch):
            mean_val = float(np.mean(tensor_nchw[i]))
            out[i, 0] = 1.0 if mean_val >= 0 else -1.0
        if normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.where(norms == 0, 1e-12, norms)
        return out[0] if batch == 1 else out


def test_presets_and_quality_pose_brightness_gates():
    ekyc_cfg = FaceTrustConfig.from_preset("ekyc")
    assert ekyc_cfg.liveness_mode == "probe_only"
    assert ekyc_cfg.max_yaw_ratio == 0.50

    with pytest.raises(ValueError):
        FaceTrustConfig.from_preset("nonexistent")

    # Frontal vs turned landmark yaw
    frontal_kp = _det(0, 0, nose_dx=0.0).keypoints
    turned_kp = _det(0, 0, nose_dx=16.0).keypoints  # 16 / 20 = 0.80 yaw ratio
    assert compute_yaw_ratio(frontal_kp) == pytest.approx(0.0)
    assert compute_yaw_ratio(turned_kp) == pytest.approx(0.80)

    dark_img = np.full((120, 120, 3), 10, dtype=np.uint8)
    bright_img = np.full((120, 120, 3), 140, dtype=np.uint8)
    box = BoundingBox(origin_x=10, origin_y=10, width=80, height=80)

    assert compute_brightness(dark_img, box) == pytest.approx(10.0)
    diag = assess_face_quality(bright_img, box, keypoints=frontal_kp)
    assert diag["brightness"] == pytest.approx(140.0)
    assert diag["yaw_ratio"] == pytest.approx(0.0)

    with pytest.raises(QualityCheckError, match="lighting"):
        validate_face_quality(dark_img, box, min_brightness=30.0)

    with pytest.raises(QualityCheckError, match="angle"):
        validate_face_quality(bright_img, box, keypoints=turned_kp, max_yaw_ratio=0.45)


def test_identify_all_and_get_all_embeddings():
    embedder = RegionEmbedder()
    auth = FaceTrust(
        detector=GroupStubDetector(),
        antispoof=RegionAntiSpoofer(),
        embedder=embedder,
    )

    # Enroll Alice using bright single-face detector temporarily
    single = FaceTrust(
        detector=GroupStubDetector([[_det(10, 10)]]),
        antispoof=RegionAntiSpoofer(),
        embedder=embedder,
        storage=auth.storage,
    )
    single.enroll("alice", np.full((150, 220, 3), 220, dtype=np.uint8))

    # Build group image: left face (x=10) real + bright, right face (x=110) spoof marker (20)
    group_img = np.full((150, 220, 3), 220, dtype=np.uint8)
    group_img[10, 110, :] = 20

    embedder.batch_calls.clear()
    group_results = auth.identify_all(group_img, top_k=1)
    assert len(group_results) == 2
    assert embedder.batch_calls == [1]  # Spoofed face filtered before batched embedding

    assert group_results[0].liveness.is_real is True
    assert group_results[0].matches[0].identity_id == "alice"

    assert group_results[1].liveness.is_real is False
    assert group_results[1].liveness.attack_type == "print"
    assert group_results[1].matches == []

    all_embs = auth.get_all_embeddings(group_img, require_liveness=False)
    assert len(all_embs) == 2

    async def _run():
        async_res = await auth.a_identify_all(group_img, top_k=1)
        assert len(async_res) == 2

    asyncio.run(_run())


def test_check_video_liveness_static_vs_natural_motion():
    real_img = np.full((150, 150, 3), 200, dtype=np.uint8)
    spoof_img = np.full((150, 150, 3), 20, dtype=np.uint8)

    # 1. Stationary photo (identical landmarks across 3 frames) -> static_replay
    static_auth = FaceTrust(
        detector=GroupStubDetector([[_det(10, 10)]]),
        antispoof=RegionAntiSpoofer(),
        embedder=RegionEmbedder(),
    )
    static_res = static_auth.check_video_liveness(
        [real_img, real_img, real_img], min_motion_score=0.005
    )
    assert static_res.is_real is False
    assert static_res.attack_type == "static_replay"
    assert static_res.motion_score == 0.0

    # 2. Live human with natural subtle motion -> Real
    moving_frames = [[_det(10, 10)], [_det(12, 11)], [_det(11, 13)]]
    live_auth = FaceTrust(
        detector=GroupStubDetector(moving_frames),
        antispoof=RegionAntiSpoofer(),
        embedder=RegionEmbedder(),
    )
    live_res = asyncio.run(
        live_auth.a_check_video_liveness([real_img, real_img, real_img], min_motion_score=0.005)
    )
    assert live_res.is_real is True
    assert live_res.real_frame_ratio == pytest.approx(1.0)
    assert live_res.motion_score > 0.005

    # 3. Spoof frames -> fails passive ratio
    spoof_res = static_auth.check_video_liveness([spoof_img, spoof_img])
    assert spoof_res.is_real is False
    assert spoof_res.attack_type == "print"


def test_benchmark_and_evaluation_metrics():
    auth = FaceTrust(
        detector=GroupStubDetector([[_det(10, 10)]]),
        antispoof=RegionAntiSpoofer(),
        embedder=RegionEmbedder(),
    )
    real_a = np.full((120, 120, 3), 220, dtype=np.uint8)
    real_b = np.full((120, 120, 3), 40, dtype=np.uint8)
    spoof = np.full((120, 120, 3), 20, dtype=np.uint8)

    lat = benchmark_latency(auth, real_a, iterations=3, warmup=1)
    assert lat["iterations"] == 3
    assert lat["mean_total_ms"] >= 0.0
    assert lat["fps"] > 0.0

    pair_metrics = evaluate_pairs(
        auth,
        genuine_pairs=[(real_a, real_a)],
        imposter_pairs=[(real_a, real_b)],
        threshold=0.40,
    )
    assert pair_metrics["far"] == 0.0
    assert pair_metrics["frr"] == 0.0
    assert pair_metrics["accuracy"] == 1.0

    pad_metrics = evaluate_liveness(auth, live_images=[real_a], spoof_images=[spoof])
    assert pad_metrics["apcer"] == 0.0
    assert pad_metrics["bpcer"] == 0.0
    assert pad_metrics["acer"] == 0.0


def test_lazy_imports_and_py_typed():
    import facetrust

    assert (Path(facetrust.__file__).parent / "py.typed").is_file()
    code = (
        "import sys, facetrust; "
        "assert 'mediapipe' not in sys.modules; "
        "assert 'onnxruntime' not in sys.modules; "
        "assert 'cv2' not in sys.modules"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(facetrust.__file__).parent.parent)}
    proc = subprocess.run([sys.executable, "-c", code], env=env, check=False)
    assert proc.returncode == 0
