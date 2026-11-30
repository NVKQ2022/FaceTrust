"""
Optional Real-Model Integration Tests (executed when cached ONNX/TFLite weights
and optional real portrait fixtures are available locally).
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
from pathlib import Path
import numpy as np
import pytest

from facetrust import FaceTrust, FaceTrustConfig


def _models_and_gles_available() -> bool:
    cache_dir = Path(
        os.getenv("FACETRUST_MODELS_DIR", Path.home() / ".cache" / "facetrust" / "models")
    )
    required = (
        "blaze_face_short_range.tflite",
        "minifasnet_v2.onnx",
        "w600k_mbf.onnx",
    )
    if not all((cache_dir / name).exists() for name in required):
        return False

    candidates = [os.getenv("FACETRUST_GLES_PATH"), "libGLESv2.so.2", "libGLESv2.so"]
    for item in candidates:
        if not item:
            continue
        try:
            ctypes.CDLL(item)
            return True
        except OSError:
            continue
    return False


@pytest.mark.skipif(
    not _models_and_gles_available(),
    reason="Cached ONNX/TFLite models or libGLESv2 not available.",
)
def test_real_models_threadpool_and_session_smoke():
    with FaceTrust() as auth:
        blank = np.full((160, 160, 3), 180, dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(auth.detect, [blank, blank, blank, blank]))
        assert all(isinstance(r, list) for r in results)


@pytest.mark.skipif(
    not (_models_and_gles_available() and os.getenv("FACETRUST_TEST_FACES_DIR")),
    reason="Real model weights or FACETRUST_TEST_FACES_DIR fixtures not configured.",
)
def test_real_portrait_e2e_genuine_and_imposter():
    faces_dir = Path(os.environ["FACETRUST_TEST_FACES_DIR"])
    genuine_a = faces_dir / "genuine_1.jpg"
    genuine_b = faces_dir / "genuine_2.jpg"
    imposter = faces_dir / "imposter.jpg"

    cfg = FaceTrustConfig(enable_liveness=False)
    with FaceTrust(config=cfg) as auth:
        res_same = auth.verify(genuine_a, genuine_b, check_liveness=False)
        res_diff = auth.verify(genuine_a, imposter, check_liveness=False)
        assert res_same.is_match is True and res_same.similarity > 0.45
        assert res_diff.is_match is False and res_diff.similarity < 0.35
