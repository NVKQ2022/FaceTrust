"""
In-Memory Vector & Identity Storage Backend using NumPy Vectorized Cosine Search.
"""

from threading import Lock
from typing import Dict, List, Optional
import numpy as np

from facetrust.backends.base.storage import BaseStorage
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import MatchResult


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).flatten()
    norm = np.linalg.norm(arr)
    if norm > 0:
        return arr / norm
    return arr


@ModelRegistry.register_storage("memory")
class MemoryStorage(BaseStorage):
    """
    Fast in-memory gallery storage for 1:N identity identification.
    Supports multi-template enrollment per identity and vectorized dot-product search.
    """

    def __init__(self, max_templates_per_identity: int = 5, **kwargs):
        self._gallery: Dict[str, List[np.ndarray]] = {}
        self._max_templates = max(1, int(max_templates_per_identity))
        self._lock = Lock()

    def enroll(
        self,
        identity_id: str,
        embedding: np.ndarray,
        replace: bool = False,
    ) -> None:
        key = str(identity_id)
        emb = _l2_normalize(embedding)
        with self._lock:
            if replace or key not in self._gallery:
                self._gallery[key] = [emb]
            else:
                templates = self._gallery[key]
                templates.append(emb)
                if len(templates) > self._max_templates:
                    del templates[0]

    def get(self, identity_id: str) -> Optional[np.ndarray]:
        """Returns the normalized centroid embedding for an identity, if present."""
        with self._lock:
            templates = self._gallery.get(str(identity_id))
            if not templates:
                return None
            if len(templates) == 1:
                return templates[0]
            centroid = np.mean(np.stack(templates, axis=0), axis=0)
            return _l2_normalize(centroid)

    def delete(self, identity_id: str) -> bool:
        with self._lock:
            return self._gallery.pop(str(identity_id), None) is not None

    def clear(self) -> None:
        """Removes all enrolled identities from memory."""
        with self._lock:
            self._gallery.clear()

    def list_identities(self) -> List[str]:
        """Returns all enrolled identity IDs."""
        with self._lock:
            return list(self._gallery.keys())

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.40,
    ) -> List[MatchResult]:
        with self._lock:
            if not self._gallery:
                return []

            q_emb = _l2_normalize(query_embedding)
            vectors: List[np.ndarray] = []
            owner_ids: List[str] = []
            for identity_id, templates in self._gallery.items():
                for tmpl in templates:
                    vectors.append(tmpl)
                    owner_ids.append(identity_id)

            matrix = np.stack(vectors, axis=0)
            sims = np.dot(matrix, q_emb)

            # Aggregate maximum similarity per unique identity_id
            best_per_id: Dict[str, float] = {}
            for idx, score in enumerate(sims):
                score_f = float(score)
                ident = owner_ids[idx]
                if ident not in best_per_id or score_f > best_per_id[ident]:
                    best_per_id[ident] = score_f

            ranked = sorted(best_per_id.items(), key=lambda item: item[1], reverse=True)
            matches: List[MatchResult] = []
            for rank_idx, (ident, score_f) in enumerate(ranked[:top_k], start=1):
                if score_f >= threshold:
                    matches.append(
                        MatchResult(
                            identity_id=ident,
                            similarity=round(score_f, 4),
                            rank=rank_idx,
                        )
                    )
            return matches

    def count(self) -> int:
        with self._lock:
            return len(self._gallery)
