"""
Zero-Dependency Persistent SQLite Identity Storage Backend.
Stores normalized float32 facial templates using Python's built-in `sqlite3`.
"""

import sqlite3
from pathlib import Path
from threading import Lock
from typing import List, Optional, Tuple, Union
import numpy as np

from facetrust.backends.base.storage import BaseStorage
from facetrust.backends.storage._common import l2_normalize, rank_multi_template_matches
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import MatchResult


@ModelRegistry.register_storage("sqlite")
class SQLiteStorage(BaseStorage):
    """
    Persistent local SQLite storage backend for 1:N identity galleries.
    Supports multi-template enrollment per identity with zero extra dependencies.

    Usage:
        >>> auth = FaceTrust(storage="sqlite:///faces.db")
    """

    def __init__(
        self,
        db_path: Union[str, Path] = "facetrust_gallery.db",
        max_templates_per_identity: int = 5,
        **kwargs,
    ):
        self.db_path = str(db_path)
        self._max_templates = max(1, int(max_templates_per_identity))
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

    def enroll(
        self,
        identity_id: str,
        embedding: np.ndarray,
        replace: bool = False,
    ) -> None:
        key = str(identity_id)
        emb = l2_normalize(embedding)
        blob = emb.astype(np.float32).tobytes()

        with self._lock:
            if replace:
                self._conn.execute("DELETE FROM face_templates WHERE identity_id = ?", (key,))

            self._conn.execute(
                "INSERT INTO face_templates (identity_id, dim, embedding) VALUES (?, ?, ?)",
                (key, int(emb.shape[0]), blob),
            )

            # Enforce per-identity template cap (evict oldest)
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
        vectors = [
            np.frombuffer(blob, dtype=np.float32, count=dim).copy() for dim, blob in rows
        ]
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
            rows = self._conn.execute(
                "SELECT identity_id, dim, embedding FROM face_templates"
            ).fetchall()
        entries: List[Tuple[str, np.ndarray]] = [
            (str(ident), np.frombuffer(blob, dtype=np.float32, count=dim).copy())
            for ident, dim, blob in rows
        ]
        return rank_multi_template_matches(
            entries=entries,
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=threshold,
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
