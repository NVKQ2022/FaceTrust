"""
Unit tests for MemoryStorage, Affine112Aligner, Detector selection strategies,
ImageCodec extensions, ModelManager integrity checks, and CLI entrypoint.
"""

import io
import zipfile
from unittest.mock import patch
import numpy as np
import pytest

from facetrust import cli
from facetrust.backends.alignment.affine_112 import Affine112Aligner
from facetrust.backends.antispoof.minifasnet import MiniFASNetAntiSpoofer
from facetrust.backends.base import BaseDetector
from facetrust.backends.storage.langchain import LangChainVectorStoreAdapter
from facetrust.backends.storage.memory import MemoryStorage
from facetrust.core.exceptions import ImageDecodeError, ModelDownloadError
from facetrust.core.types import BoundingBox, FaceDetection, FacialKeypoints, Point2D
from facetrust.utils.downloader import MODEL_METADATA, ModelManager, compute_sha256
from facetrust.utils.image import ImageCodec


def test_memory_storage_multi_template_and_management():
    store = MemoryStorage(max_templates_per_identity=2)

    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[1] = 1.0
    v3 = np.zeros(512, dtype=np.float32)
    v3[2] = 1.0

    store.enroll("alice", v1)
    store.enroll("alice", v2)
    assert store.count() == 1
    assert store.list_identities() == ["alice"]

    # Query aligned with second template v2 should match alice at 1.0
    matches = store.search(v2, top_k=1, threshold=0.90)
    assert len(matches) == 1
    assert matches[0].identity_id == "alice"
    assert matches[0].similarity == pytest.approx(1.0)

    # Enrolling v3 pushes out v1 (max_templates=2)
    store.enroll("alice", v3)
    assert store.search(v1, top_k=1, threshold=0.50) == []
    assert len(store.search(v3, top_k=1, threshold=0.90)) == 1

    # replace=True overwrites old templates
    store.enroll("alice", v1, replace=True)
    assert len(store.search(v1, top_k=1, threshold=0.90)) == 1
    assert store.search(v3, top_k=1, threshold=0.50) == []

    # Centroid get, delete, clear
    assert store.get("alice") is not None
    assert store.delete("alice") is True
    assert store.delete("alice") is False
    store.enroll("bob", v2)
    store.clear()
    assert store.count() == 0


def test_affine_112_aligner_and_normalize():
    aligner = Affine112Aligner()
    img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    det = FaceDetection(
        bbox=BoundingBox(origin_x=40, origin_y=40, width=100, height=100),
        confidence=0.99,
        keypoints=FacialKeypoints(
            right_eye=Point2D(x=65, y=75),
            left_eye=Point2D(x=115, y=75),
            nose_tip=Point2D(x=90, y=100),
            mouth_center=Point2D(x=90, y=125),
        ),
    )

    aligned = aligner.align_and_crop(img, det)
    assert aligned.shape == (112, 112, 3)
    assert aligned.dtype == np.uint8

    tensor = aligner.normalize_tensor(aligned)
    assert tensor.shape == (1, 3, 112, 112)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= -1.0 and float(tensor.max()) <= 1.0


def test_minifasnet_crop_clamping():
    spoofer = MiniFASNetAntiSpoofer.__new__(MiniFASNetAntiSpoofer)
    spoofer.scale = 2.7
    spoofer.target_size = (80, 80)

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    patch = spoofer._crop_expanded_patch(
        img, BoundingBox(origin_x=0, origin_y=0, width=30, height=30)
    )
    assert patch.shape == (80, 80, 3)


def test_detector_selection_strategies():
    class MultiFaceDetector(BaseDetector):
        @property
        def name(self) -> str:
            return "Multi"

        def detect(self, image_bgr: np.ndarray):
            kp = FacialKeypoints(
                right_eye=Point2D(x=1, y=1),
                left_eye=Point2D(x=2, y=1),
                nose_tip=Point2D(x=1.5, y=2),
                mouth_center=Point2D(x=1.5, y=3),
            )
            small_high_conf = FaceDetection(
                bbox=BoundingBox(origin_x=0, origin_y=0, width=20, height=20),
                confidence=0.99,
                keypoints=kp,
            )
            large_med_conf = FaceDetection(
                bbox=BoundingBox(origin_x=50, origin_y=50, width=100, height=100),
                confidence=0.75,
                keypoints=kp,
            )
            return [small_high_conf, large_med_conf]

    det = MultiFaceDetector()
    dummy = np.zeros((200, 200, 3), dtype=np.uint8)
    assert det.detect_best(dummy, strategy="confidence").confidence == 0.99
    assert det.detect_best(dummy, strategy="largest").bbox.width == 100
    assert det.detect_best(dummy, strategy="prominent").bbox.width == 100


def test_image_codec_rgb_and_url_and_errors():
    # RGB array converted properly to BGR
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # Pure Red in RGB
    bgr = ImageCodec.to_bgr(rgb, color_format="rgb")
    assert bgr[0, 0, 2] == 255 and bgr[0, 0, 0] == 0

    with pytest.raises(ImageDecodeError):
        ImageCodec.to_bgr(b"not_an_image_payload")

    # Mock URL fetch returning PNG bytes
    png_b64 = ImageCodec.to_base64(bgr, format=".png")
    import base64

    png_bytes = base64.b64decode(png_b64)

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return png_bytes

    with patch("facetrust.utils.image.urllib.request.urlopen", return_value=FakeResp()):
        loaded = ImageCodec.to_bgr("https://example.com/face.png")
        assert loaded.shape == (10, 10, 3)


def test_langchain_distance_to_similarity_conversion():
    class Doc:
        def __init__(self, identity):
            self.page_content = f"biometric_identity:{identity}"
            self.metadata = {"identity_id": identity}

    class DistanceStore:
        def similarity_search_by_vector_with_score(self, emb, k=1):
            # L2 distance 0.2 -> cosine sim = 1 - 0.04/2 = 0.98
            # L2 distance 1.4 -> cosine sim = 1 - 1.96/2 = 0.02
            return [(Doc("alice"), 0.2), (Doc("bob"), 1.4)][:k]

    adapter = LangChainVectorStoreAdapter(DistanceStore(), score_is_distance=True)
    matches = adapter.search(np.ones(512, dtype=np.float32), top_k=2, threshold=0.50)
    assert len(matches) == 1
    assert matches[0].identity_id == "alice"
    assert matches[0].similarity == pytest.approx(0.98)


def test_model_manager_integrity_and_atomic_zip(tmp_path):
    dummy_model = tmp_path / "test.onnx"
    dummy_model.write_bytes(b"valid_weights_payload")
    digest = compute_sha256(dummy_model)

    assert ModelManager.verify_integrity(dummy_model, digest) is True
    assert ModelManager.verify_integrity(dummy_model, "0" * 64) is False

    # Build a fake zip payload for strict checksum error test
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("w600k_mbf.onnx", b"corrupted_content")

    def fake_retrieve(url, filename, reporthook=None):
        with open(filename, "wb") as f:
            f.write(zip_buf.getvalue())

    cache = tmp_path / "cache"
    with patch("facetrust.utils.downloader.urllib.request.urlretrieve", side_effect=fake_retrieve):
        with pytest.raises(ModelDownloadError, match="SHA-256 mismatch"):
            ModelManager.get_model_path("arcface_mobile", cache_dir=cache, verify_checksum=True)

    # Ensure atomic download left no partial target or temp files behind
    assert not (cache / MODEL_METADATA["arcface_mobile"]["filename"]).exists()
    assert list(cache.glob("*.tmp")) == []


def test_cli_info_command():
    assert cli.main(["info"]) == 0
