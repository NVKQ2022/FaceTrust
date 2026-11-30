"""
Integration tests for the FaceTrust FastAPI microservice endpoints and error mapping.
"""

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from facetrust.backends.base import BaseAntiSpoofer, BaseDetector, BaseEmbedder
from facetrust.core.client import FaceTrust
from facetrust.core.types import (
    BoundingBox,
    FaceDetection,
    FacialKeypoints,
    LivenessResult,
    Point2D,
)
from facetrust.server import create_app
from facetrust.utils.image import ImageCodec


class StubServerDetector(BaseDetector):
    @property
    def name(self) -> str:
        return "StubServerDetector"

    def detect(self, image_bgr: np.ndarray):
        # All-dark [0] triggers no-face (422)
        if int(np.mean(image_bgr)) == 0:
            return []
        return [
            FaceDetection(
                bbox=BoundingBox(origin_x=10, origin_y=10, width=80, height=80),
                confidence=0.99,
                keypoints=FacialKeypoints(
                    right_eye=Point2D(x=30, y=35),
                    left_eye=Point2D(x=70, y=35),
                    nose_tip=Point2D(x=50, y=55),
                    mouth_center=Point2D(x=50, y=75),
                ),
            )
        ]


class StubServerSpoofer(BaseAntiSpoofer):
    @property
    def name(self) -> str:
        return "StubServerSpoofer"

    def check_liveness(self, image_bgr: np.ndarray, bbox: BoundingBox) -> LivenessResult:
        if int(np.mean(image_bgr)) < 30:
            return LivenessResult(
                is_real=False, confidence=0.15, label="Spoof", attack_type="print"
            )
        return LivenessResult(is_real=True, confidence=0.95, label="Real")


class StubServerEmbedder(BaseEmbedder):
    @property
    def name(self) -> str:
        return "StubServerEmbedder"

    @property
    def embedding_dim(self) -> int:
        return 512

    def extract(self, tensor_nchw: np.ndarray, normalize: bool = True) -> np.ndarray:
        if tensor_nchw.ndim == 3:
            tensor_nchw = np.expand_dims(tensor_nchw, axis=0)
        out = np.zeros((tensor_nchw.shape[0], 512), dtype=np.float32)
        out[:, 0] = 1.0
        return out[0] if tensor_nchw.shape[0] == 1 else out


def _png_bytes(fill: int) -> bytes:
    import base64

    arr = np.full((100, 100, 3), fill, dtype=np.uint8)
    return base64.b64decode(ImageCodec.to_base64(arr, format=".png"))


def test_fastapi_endpoints_and_exception_mapping():
    auth = FaceTrust(
        detector=StubServerDetector(),
        antispoof=StubServerSpoofer(),
        embedder=StubServerEmbedder(),
    )
    app = create_app(auth=auth)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"

    real_bytes = _png_bytes(200)
    spoof_bytes = _png_bytes(15)
    zero_bytes = _png_bytes(0)

    # 1. Verify match
    resp = client.post(
        "/verify",
        files={
            "image1": ("a.png", real_bytes, "image/png"),
            "image2": ("b.png", real_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200
    assert resp.json()["is_trusted"] is True

    # 2. Liveness check
    live = client.post("/liveness", files={"image": ("a.png", real_bytes, "image/png")})
    assert live.status_code == 200 and live.json()["is_real"] is True

    # 3. Enroll + Identify + Identify-all + Delete
    enr = client.post(
        "/enroll",
        data={"identity_id": "alice"},
        files={"image": ("a.png", real_bytes, "image/png")},
    )
    assert enr.status_code == 200 and enr.json()["enrolled"] is True

    ident = client.post("/identify", files={"image": ("p.png", real_bytes, "image/png")})
    assert ident.status_code == 200
    assert ident.json()["matches"][0]["identity_id"] == "alice"

    grp = client.post("/identify-all", files={"image": ("g.png", real_bytes, "image/png")})
    assert grp.status_code == 200 and grp.json()["faces"][0]["matches"][0]["identity_id"] == "alice"

    assert client.delete("/identities/alice").json()["deleted"] is True

    # 4. Domain exception HTTP mappings (422 no face, 403 spoof, 400 bad image)
    no_face_r = client.post("/identify", files={"image": ("z.png", zero_bytes, "image/png")})
    assert no_face_r.status_code == 422

    spoof_r = client.post("/identify", files={"image": ("s.png", spoof_bytes, "image/png")})
    assert spoof_r.status_code == 403
    assert spoof_r.json()["attack_type"] == "print"

    bad_r = client.post("/liveness", files={"image": ("bad.png", b"corrupt", "image/png")})
    assert bad_r.status_code == 400


def test_fastapi_api_key_and_upload_size_limit():
    auth = FaceTrust(
        detector=StubServerDetector(),
        antispoof=StubServerSpoofer(),
        embedder=StubServerEmbedder(),
    )
    app = create_app(auth=auth, api_key="secret-token", max_upload_bytes=120)
    client = TestClient(app)
    real_bytes = _png_bytes(200)

    # Health remains accessible without key
    assert client.get("/health").status_code == 200

    # Protected routes enforce API key
    unauth = client.post("/liveness", files={"image": ("a.png", real_bytes, "image/png")})
    assert unauth.status_code == 401

    wrong = client.post(
        "/liveness",
        headers={"X-API-Key": "wrong"},
        files={"image": ("a.png", real_bytes, "image/png")},
    )
    assert wrong.status_code == 401

    # Payload over 120 bytes returns 413 Payload Too Large when authorized
    too_big = client.post(
        "/liveness",
        headers={"Authorization": "Bearer secret-token"},
        files={"image": ("a.png", b"x" * 200, "image/png")},
    )
    assert too_big.status_code == 413
