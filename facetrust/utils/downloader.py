"""
Autonomous Model Cache & Downloader: Fetches required deep learning model
weights on demand, performs atomic writes, and verifies local cache integrity.
"""

import hashlib
import logging
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from facetrust.core.exceptions import ModelDownloadError

logger = logging.getLogger("facetrust.downloader")

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "facetrust" / "models"
_WARNED_KEYS: set = set()

MODEL_METADATA = {
    "blazeface": {
        "filename": "blaze_face_short_range.tflite",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
        ),
        "is_zip": False,
        "sha256": "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        "strict_checksum": False,  # Upstream /latest/ URL may rotate over time
        "license": "Apache-2.0",
        "commercial_use": True,
    },
    "minifasnet": {
        "filename": "minifasnet_v2.onnx",
        "url": (
            "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/"
            "resolve/main/minifasnet_v2.onnx"
        ),
        "is_zip": False,
        "sha256": "d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b",
        "strict_checksum": True,
        "license": "Apache-2.0",
        "commercial_use": True,
    },
    "arcface_mobile": {
        "filename": "w600k_mbf.onnx",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
        "is_zip": True,
        "zip_target": "w600k_mbf.onnx",
        "sha256": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
        "strict_checksum": True,
        "license": "InsightFace Non-Commercial (WebFace600K)",
        "commercial_use": False,
    },
}


class DownloadProgressBar(tqdm):
    """Progress hook adapter for urllib downloads."""

    def update_to(self, b: int = 1, bsize: int = 1, tsize: Optional[int] = None) -> None:
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Computes the hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelManager:
    """Manages local model weights downloading, caching, and integrity checks."""

    @classmethod
    def verify_integrity(cls, file_path: Path, expected_sha256: Optional[str]) -> bool:
        """Returns True if file exists, is non-empty, and matches SHA-256 (if provided)."""
        if not file_path.exists() or file_path.stat().st_size == 0:
            return False
        if not expected_sha256:
            return True
        return compute_sha256(file_path).lower() == expected_sha256.lower()

    @classmethod
    def get_model_path(
        cls,
        model_key: str,
        cache_dir: Optional[Path] = None,
        verify_checksum: bool = True,
    ) -> Path:
        """
        Returns the resolved local path to the model file.
        Downloads atomically on demand if missing or corrupted.
        """
        key = model_key.lower()
        if key not in MODEL_METADATA:
            raise KeyError(
                f"Unknown model key: '{key}'. Supported: {list(MODEL_METADATA.keys())}"
            )

        meta = MODEL_METADATA[key]
        if not meta.get("commercial_use", True) and key not in _WARNED_KEYS:
            _WARNED_KEYS.add(key)
            logger.warning(
                "Model '%s' carries upstream license restriction: %s. "
                "Verify commercial eligibility before production redistribution.",
                key,
                meta.get("license", "non-commercial"),
            )
        expected_sha256 = meta.get("sha256")
        strict = meta.get("strict_checksum", True)

        target_dir = Path(cache_dir or os.getenv("FACETRUST_MODELS_DIR", DEFAULT_CACHE_DIR))
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / meta["filename"]

        if target_path.exists() and target_path.stat().st_size > 0:
            if not verify_checksum or cls.verify_integrity(target_path, expected_sha256):
                return target_path
            if not strict:
                logger.warning(
                    "Checksum differs from pinned baseline for %s at %s; keeping upstream file.",
                    key,
                    target_path,
                )
                return target_path
            logger.warning(
                "Cached model %s failed SHA-256 verification; re-downloading.",
                target_path,
            )

        # Fallback lookup in ./models only when user did not request an explicit cache_dir
        if cache_dir is None and not os.getenv("FACETRUST_MODELS_DIR"):
            local_fallback = Path("models") / meta["filename"]
            if local_fallback.exists() and local_fallback.stat().st_size > 0:
                valid = (
                    not verify_checksum
                    or not strict
                    or cls.verify_integrity(local_fallback, expected_sha256)
                )
                if valid:
                    return local_fallback.resolve()

        cls._download(meta, target_dir, target_path, verify_checksum=verify_checksum)
        return target_path

    @classmethod
    def prefetch_all(cls, cache_dir: Optional[Path] = None) -> List[Path]:
        """Downloads and caches all built-in model weights."""
        return [cls.get_model_path(key, cache_dir=cache_dir) for key in MODEL_METADATA]

    @classmethod
    def _download(
        cls,
        meta: dict,
        target_dir: Path,
        target_path: Path,
        verify_checksum: bool = True,
    ) -> None:
        url = meta["url"]
        filename = meta["filename"]
        expected_sha256 = meta.get("sha256")
        strict = meta.get("strict_checksum", True)
        tmp_download = target_dir / f".{filename}.download.tmp"
        tmp_final = target_dir / f".{filename}.tmp"

        try:
            logger.info("Downloading %s from %s...", filename, url)
            with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=filename) as t:
                urllib.request.urlretrieve(url, filename=str(tmp_download), reporthook=t.update_to)

            if meta.get("is_zip"):
                zip_target = meta["zip_target"]
                with zipfile.ZipFile(tmp_download, "r") as z:
                    member_name = next(
                        (m for m in z.namelist() if Path(m).name == zip_target or m == zip_target),
                        None,
                    )
                    if not member_name:
                        raise ModelDownloadError(
                            f"Expected model '{zip_target}' not found in archive '{url}'."
                        )
                    with z.open(member_name) as src, open(tmp_final, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            else:
                shutil.move(str(tmp_download), str(tmp_final))

            if verify_checksum and expected_sha256:
                actual_sha256 = compute_sha256(tmp_final)
                if actual_sha256.lower() != expected_sha256.lower():
                    msg = (
                        f"SHA-256 mismatch for {filename}: expected {expected_sha256}, "
                        f"got {actual_sha256}."
                    )
                    if strict:
                        raise ModelDownloadError(msg)
                    logger.warning(msg)

            os.replace(str(tmp_final), str(target_path))
            logger.info("Successfully cached %s at %s", filename, target_path)
        except ModelDownloadError:
            raise
        except Exception as exc:
            raise ModelDownloadError(f"Failed to download model '{filename}': {exc}") from exc
        finally:
            for leftover in (tmp_download, tmp_final):
                if leftover.exists():
                    try:
                        leftover.unlink()
                    except OSError:
                        pass
