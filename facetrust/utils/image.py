"""
Universal Image Codec: Ingests diverse image representations and produces
standardized BGR uint8 NumPy arrays for computer vision pipelines.
"""

import base64
from pathlib import Path
from typing import Union
import urllib.request
import cv2
import numpy as np
from PIL import Image

from facetrust.core.exceptions import ImageDecodeError


class ImageCodec:
    """Decodes file paths, HTTP(S) URLs, PIL Images, bytes, and Base64 into BGR arrays."""

    @classmethod
    def to_bgr(
        cls,
        image_input: Union[str, Path, bytes, bytearray, np.ndarray, Image.Image],
        color_format: str = "bgr",
        url_timeout: float = 10.0,
    ) -> np.ndarray:
        """
        Converts any supported image format to a 3-channel BGR numpy array.

        Args:
            image_input: File path, URL, Base64 string, raw bytes, PIL Image, or ndarray.
            color_format: Channel order when `image_input` is an ndarray ("bgr" or "rgb").
            url_timeout: Timeout in seconds when fetching remote http(s) URLs.
        """
        # 1. NumPy array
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

        # 2. PIL Image
        if isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # 3. Path, URL, or Base64 string
        if isinstance(image_input, (Path, str)):
            str_path = str(image_input)

            if str_path.startswith(("http://", "https://")):
                return cls._decode_url(str_path, timeout=url_timeout)

            if str_path.startswith("data:image") or len(str_path) > 500:
                return cls._decode_base64(str_path)

            file_path = Path(str_path)
            if file_path.exists() and file_path.is_file():
                img = cv2.imread(str(file_path))
                if img is None:
                    raise ImageDecodeError(f"Failed to load image from file path: '{file_path}'")
                return img

            # Fallback attempt at short raw Base64 strings
            try:
                return cls._decode_base64(str_path)
            except Exception:
                raise FileNotFoundError(f"Image file does not exist: '{file_path}'")

        # 4. Raw bytes
        if isinstance(image_input, (bytes, bytearray)):
            np_arr = np.frombuffer(image_input, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ImageDecodeError("Failed to decode image from raw bytes.")
            return img

        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    @classmethod
    def _decode_url(cls, url: str, timeout: float = 10.0) -> np.ndarray:
        """Downloads and decodes an image from an HTTP(S) URL."""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FaceTrust/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
        except Exception as exc:
            raise ImageDecodeError(f"Failed to fetch image from URL '{url}': {exc}") from exc

        np_arr = np.frombuffer(raw_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageDecodeError(f"Downloaded content from '{url}' is not a valid image.")
        return img

    @classmethod
    def _decode_base64(cls, base64_str: str) -> np.ndarray:
        """Decodes standard or Data-URI Base64 string into BGR image."""
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(base64_str)
            np_arr = np.frombuffer(raw_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as exc:
            raise ImageDecodeError(f"Failed to decode Base64 image: {exc}") from exc
        if img is None:
            raise ImageDecodeError("Failed to decode image from Base64 string.")
        return img

    @classmethod
    def to_base64(cls, image_bgr: np.ndarray, format: str = ".jpg") -> str:
        """Encodes a BGR array to a Base64 JPEG/PNG string."""
        success, buffer = cv2.imencode(format, image_bgr)
        if not success:
            raise RuntimeError("Failed to encode image to buffer.")
        return base64.b64encode(buffer).decode("utf-8")
