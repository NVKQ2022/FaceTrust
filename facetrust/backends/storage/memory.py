"""
In-Memory Vector & Identity Storage Backend using NumPy Vectorized Cosine Search.
"""

from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Union
import numpy as np

from facetrust.backends.base.storage import BaseStorage
from facetrust.backends.storage._common import l2_normalize, rank_multi_template_matches
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import MatchResult


@ModelRegistry.register_storage("memory")
class MemoryStorage(BaseStorage):
    """
    Fast in-memory gallery storage for 1:N identity identification.
    Supports multi-template enrollment, snapshot save/load, and dot-product search.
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
        emb = l2_normalize(embedding)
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
            return l2_normalize(centroid)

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
            entries = [
                (ident, tmpl)
                for ident, templates in self._gallery.items()
                for tmpl in templates
            ]
        return rank_multi_template_matches(
            entries=entries,
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=threshold,
        )

    def count(self) -> int:
        with self._lock:
            return len(self._gallery)

    def save(self, path: Union[str, Path]) -> Path:
        """Persists the current gallery to a compressed .npz snapshot file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            ids: List[str] = []
            vectors: List[np.ndarray] = []
            for ident, templates in self._gallery.items():
                for tmpl in templates:
                    ids.append(ident)
                    vectors.append(tmpl)

            if vectors:
                arr_ids = np.array(ids, dtype=str)
                arr_vecs = np.stack(vectors, axis=0)
            else:
                arr_ids = np.array([], dtype=str)
                arr_vecs = np.empty((0, 512), dtype=np.float32)

        np.savez_compressed(str(target), ids=arr_ids, vectors=arr_vecs)
        return target

    def load(self, path: Union[str, Path], merge: bool = False) -> int:
        """Loads enrolled embeddings from a .npz snapshot created by `save()`."""
        data = np.load(str(path), allow_pickle=False)
        ids = data["ids"]
        vectors = data["vectors"]
        with self._lock:
            if not merge:
                self._gallery.clear()
            for ident, vec in zip(ids, vectors):
                key = str(ident)
                templates = self._gallery.setdefault(key, [])
                templates.append(l2_normalize(vec))
                if len(templates) > self._max_templates:
                    del templates[0]
            return len(self._gallery)
