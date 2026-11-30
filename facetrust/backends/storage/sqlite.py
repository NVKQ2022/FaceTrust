"""
Zero-Dependency Persistent SQLite Identity Storage Backend.
Stores normalized float32 facial templates using Python's built-in `sqlite3`,
with optional AES/Fernet encryption at rest via `cryptography`.
"""

import os
import sqlite3
from pathlib import Path
from threading import Lock
from typing import Any, List, Optional, Tuple, Union
import numpy as np

from facetrust.backends.base.storage import BaseStorage
from facetrust.backends.storage._common import (
    l2_normalize,
    rank_multi_template_matches,
    validate_embedding_dim,
)
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import MatchResult


def _build_cipher(encryption_key: Optional[Union[str, bytes]]) -> Optional[Any]:
    raw_key = encryption_key or os.getenv("FACETRUST_ENCRYPTION_KEY")
    if not raw_key:
        return None
    try:
        from cryptography.fernet import Fernet
    except ImportError as exc:
        raise ImportError(
            "cryptography is required when encryption_key is configured. "
            "Install with: pip install cryptography"
        ) from exc
    key_bytes = raw_key.encode("utf-8") if isinstance(raw_key, str) else raw_key
    return Fernet(key_bytes)


@ModelRegistry.register_storage("sqlite")
class SQLiteStorage(BaseStorage):
    """
    Persistent local SQLite storage backend for 1:N identity galleries.
    Supports multi-template enrollment, dimension checks, and optional encryption at rest.

    Usage:
        >>> auth = FaceTrust(storage="sqlite:///faces.db")
    """

    def __init__(
        self,
        db_path: Union[str, Path] = "facetrust_gallery.db",
        max_templates_per_identity: int = 5,
        embedding_dim: Optional[int] = None,
        encryption_key: Optional[Union[str, bytes]] = None,
        **kwargs,
    ):
        self.db_path = str(db_path)
        self._max_templates = max(1, int(max_templates_per_identity))
        self._configured_dim = embedding_dim
        self._cipher = _build_cipher(encryption_key)
        self._lock = Lock()

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS face_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                identity_id TEXT NOT NULL,
                dim INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_face_identity ON face_templates (identity_id)"
        )
        self._conn.commit()
        self._expected_dim = self._detect_existing_dim() or embedding_dim

    def _detect_existing_dim(self) -> Optional[int]:
        row = self._conn.execute("SELECT dim FROM face_templates LIMIT 1").fetchone()
        return int(row[0]) if row else None

    def _encode_blob(self, emb: np.ndarray) -> bytes:
        raw = emb.astype(np.float32).tobytes()
        return self._cipher.encrypt(raw) if self._cipher is not None else raw

    def _decode_blob(self, blob: bytes, dim: int) -> np.ndarray:
        raw = self._cipher.decrypt(blob) if self._cipher is not None else blob
        return np.frombuffer(raw, dtype=np.float32, count=dim).copy()

    def enroll(
        self,
        identity_id: str,
        embedding: np.ndarray,
        replace: bool = False,
    ) -> None:
        key = str(identity_id)
        emb = l2_normalize(embedding)
        dim = validate_embedding_dim(emb, self._expected_dim)
        blob = self._encode_blob(emb)

        with self._lock:
            if self._expected_dim is None:
                self._expected_dim = dim
            if replace:
                self._conn.execute("DELETE FROM face_templates WHERE identity_id = ?", (key,))

            self._conn.execute(
                "INSERT INTO face_templates (identity_id, dim, embedding) VALUES (?, ?, ?)",
                (key, dim, blob),
            )

            rows = self._conn.execute(
                "SELECT id FROM face_templates WHERE identity_id = ? ORDER BY id ASC",
                (key,),
            ).fetchall()
            excess = len(rows) - self._max_templates
            if excess > 0:
                evict_ids = [(r[0],) for r in rows[:excess]]
                self._conn.executemany("DELETE FROM face_templates WHERE id = ?", evict_ids)

            self._conn.commit()

    def get(self, identity_id: str) -> Optional[np.ndarray]:
        key = str(identity_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT dim, embedding FROM face_templates WHERE identity_id = ?",
                (key,),
            ).fetchall()
        if not rows:
            return None
        vectors = [self._decode_blob(blob, dim) for dim, blob in rows]
        if len(vectors) == 1:
            return vectors[0]
        return l2_normalize(np.mean(np.stack(vectors, axis=0), axis=0))

    def delete(self, identity_id: str) -> bool:
        key = str(identity_id)
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM face_templates WHERE identity_id = ?", (key,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM face_templates")
            self._conn.commit()
            self._expected_dim = self._configured_dim

    def list_identities(self) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT identity_id FROM face_templates ORDER BY identity_id ASC"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.40,
    ) -> List[MatchResult]:
        with self._lock:
            expected_dim = self._expected_dim
            rows = self._conn.execute(
                "SELECT identity_id, dim, embedding FROM face_templates"
            ).fetchall()
        entries: List[Tuple[str, np.ndarray]] = [
            (str(ident), self._decode_blob(blob, dim)) for ident, dim, blob in rows
        ]
        return rank_multi_template_matches(
            entries=entries,
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=threshold,
            expected_dim=expected_dim,
        )

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(DISTINCT identity_id) FROM face_templates"
            ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]
