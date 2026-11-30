"""
Universal Image Codec: Ingests diverse image representations and produces
EXIF-corrected, standardized BGR uint8 NumPy arrays for computer vision pipelines.
"""

import base64
import io
from pathlib import Path
from typing import Optional, Union
import urllib.request
import cv2
import numpy as np
from PIL import Image, ImageOps

from facetrust.core.exceptions import ImageDecodeError

DEFAULT_MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB safety limit


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Applies EXIF orientation transposition cleanly and converts to uint8 BGR ndarray."""
    oriented = ImageOps.exif_transpose(pil_img)
    if oriented is not None:
        pil_img = oriented
    rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bytes_to_bgr(raw_bytes: Union[bytes, bytearray], max_bytes: Optional[int]) -> np.ndarray:
    if max_bytes is not None and len(raw_bytes) > max_bytes:
        raise ImageDecodeError(
            f"Image payload ({len(raw_bytes)} bytes) exceeds max limit ({max_bytes} bytes)."
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _pil_to_bgr(img)
    except ImageDecodeError:
        raise
    except Exception:
        # Fallback to OpenCV decoding for codecs Pillow doesn't handle
        np_arr = np.frombuffer(raw_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageDecodeError("Failed to decode image from raw bytes.")
        return img


class ImageCodec:
    """Decodes file paths, HTTP(S) URLs, PIL Images, bytes, and Base64 into BGR arrays."""

    @classmethod
    def to_bgr(
        cls,
        image_input: Union[str, Path, bytes, bytearray, np.ndarray, Image.Image],
        color_format: str = "bgr",
        url_timeout: float = 10.0,
        max_bytes: Optional[int] = DEFAULT_MAX_IMAGE_BYTES,
    ) -> np.ndarray:
        """
        Converts any supported image format to an EXIF-oriented 3-channel BGR numpy array.
        """
        if isinstance(image_input, np.ndarray):
            fmt = color_format.lower()
            if fmt not in ("bgr", "rgb"):
                raise ValueError(
                    f"Unsupported color_format '{color_format}'; expected 'bgr' or 'rgb'."
                )
            if image_input.ndim == 2:
                return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            if image_input.ndim == 3:
                channels = image_input.shape[2]
                if channels == 3:
                    if fmt == "rgb":
                        return cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
                    return image_input
                if channels == 4:
                    code = cv2.COLOR_RGBA2BGR if fmt == "rgb" else cv2.COLOR_BGRA2BGR
                    return cv2.cvtColor(image_input, code)
            raise ImageDecodeError(f"Invalid numpy image shape: {image_input.shape}")

        if isinstance(image_input, Image.Image):
            return _pil_to_bgr(image_input)

        if isinstance(image_input, (Path, str)):
            str_path = str(image_input)
            if str_path.startswith(("http://", "https://")):
                return cls._decode_url(str_path, timeout=url_timeout, max_bytes=max_bytes)
            if str_path.startswith("data:image") or len(str_path) > 500:
                return cls._decode_base64(str_path, max_bytes=max_bytes)

            file_path = Path(str_path)
            if file_path.exists() and file_path.is_file():
                raw = file_path.read_bytes()
                return _bytes_to_bgr(raw, max_bytes=max_bytes)

            try:
                return cls._decode_base64(str_path, max_bytes=max_bytes)
            except Exception:
                raise FileNotFoundError(f"Image file does not exist: '{file_path}'")

        if isinstance(image_input, (bytes, bytearray)):
            return _bytes_to_bgr(image_input, max_bytes=max_bytes)

        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    @classmethod
    def _decode_url(
        cls,
        url: str,
        timeout: float = 10.0,
        max_bytes: Optional[int] = DEFAULT_MAX_IMAGE_BYTES,
    ) -> np.ndarray:
        """Downloads and decodes an image from an HTTP(S) URL with bounded streaming."""
        if not url.startswith(("http://", "https://")):
            raise ImageDecodeError("Only http:// and https:// URLs are permitted.")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FaceTrust/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                chunks = []
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if max_bytes is not None and total > max_bytes:
                        raise ImageDecodeError(
                            f"Remote image exceeded max size limit ({max_bytes} bytes)."
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
        except ImageDecodeError:
            raise
        except Exception as exc:
            raise ImageDecodeError(f"Failed to fetch image from URL '{url}': {exc}") from exc

        return _bytes_to_bgr(raw_bytes, max_bytes=max_bytes)

    @classmethod
    def _decode_base64(
        cls,
        base64_str: str,
        max_bytes: Optional[int] = DEFAULT_MAX_IMAGE_BYTES,
    ) -> np.ndarray:
        """Decodes standard or Data-URI Base64 string into BGR image."""
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(base64_str, validate=True)
        except Exception as exc:
            raise ImageDecodeError(f"Failed to decode Base64 image: {exc}") from exc
        return _bytes_to_bgr(raw_bytes, max_bytes=max_bytes)

    @classmethod
    def to_base64(cls, image_bgr: np.ndarray, format: str = ".jpg") -> str:
        """Encodes a BGR array to a Base64 JPEG/PNG string."""
        success, buffer = cv2.imencode(format, image_bgr)
        if not success:
            raise RuntimeError("Failed to encode image to buffer.")
        return base64.b64encode(buffer).decode("utf-8")
