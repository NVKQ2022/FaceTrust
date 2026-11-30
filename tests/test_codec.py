"""
Tests for Universal ImageCodec.
"""

import base64
import io
from unittest.mock import patch
import numpy as np
import pytest
from PIL import Image

from facetrust.core.exceptions import ImageDecodeError
from facetrust.utils.image import ImageCodec


def test_image_codec_numpy_array():
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    bgr = ImageCodec.to_bgr(arr)
    assert bgr.shape == (100, 100, 3)


def test_image_codec_pil_image():
    pil_img = Image.new("RGB", (80, 80), color=(255, 0, 0))
    bgr = ImageCodec.to_bgr(pil_img)
    assert bgr.shape == (80, 80, 3)
    # Check red channel is converted to BGR correctly (B=0, G=0, R=255)
    assert bgr[0, 0, 2] == 255
    assert bgr[0, 0, 0] == 0


def test_image_codec_base64_roundtrip():
    original = np.full((50, 50, 3), 128, dtype=np.uint8)
    b64_str = ImageCodec.to_base64(original)
    decoded = ImageCodec.to_bgr(b64_str)
    assert decoded.shape == (50, 50, 3)


def test_image_codec_rgb_and_url_and_errors():
    # RGB array converted properly to BGR
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # Pure Red in RGB
    bgr = ImageCodec.to_bgr(rgb, color_format="rgb")
    assert bgr[0, 0, 2] == 255 and bgr[0, 0, 0] == 0

    with pytest.raises(ImageDecodeError):
        ImageCodec.to_bgr(b"not_an_image_payload")

    # Mock URL fetch returning PNG bytes
    png_bytes = base64.b64decode(ImageCodec.to_base64(bgr, format=".png"))

    class FakeResp:
        def __init__(self):
            self._buf = io.BytesIO(png_bytes)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            return self._buf.read(n)

    with patch("facetrust.utils.image.urllib.request.urlopen", return_value=FakeResp()):
        loaded = ImageCodec.to_bgr("https://example.com/face.png")
        assert loaded.shape == (10, 10, 3)

    # Max payload byte cap enforcement
    with pytest.raises(ImageDecodeError, match="exceeds max limit"):
        ImageCodec.to_bgr(png_bytes, max_bytes=10)

    with patch("facetrust.utils.image.urllib.request.urlopen", return_value=FakeResp()):
        with pytest.raises(ImageDecodeError, match="exceeded max size limit"):
            ImageCodec.to_bgr("https://example.com/face.png", max_bytes=10)


def test_image_codec_exif_orientation_transposition():
    # Create a 40x20 wide image tagged with EXIF Orientation=6 (rotate 90 CW / 270 CCW)
    wide = Image.new("RGB", (40, 20), color=(255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Orientation = 6
    buf = io.BytesIO()
    wide.save(buf, format="JPEG", exif=exif)

    bgr = ImageCodec.to_bgr(buf.getvalue())
    # Oriented upright: height=40, width=20
    assert bgr.shape == (40, 20, 3)
