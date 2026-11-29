"""
LangChain VectorStore Adapter: Bridges any LangChain VectorStore instance
(Qdrant, Chroma, FAISS, Pinecone, Milvus, etc.) to FaceTrust's BaseStorage contract.
"""

import logging
from typing import Any, Iterable, List, Optional, Tuple
import numpy as np

from facetrust.backends.base.storage import BaseStorage
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import MatchResult

logger = logging.getLogger("facetrust.storage.langchain")


@ModelRegistry.register_storage("langchain")
class LangChainVectorStoreAdapter(BaseStorage):
    """Adapts any LangChain VectorStore so it can be passed as `FaceTrust(storage=db)`."""

    def __init__(self, vectorstore: Any, score_is_distance: bool = False, **kwargs):
        self.vectorstore = vectorstore
        self.score_is_distance = score_is_distance

    @staticmethod
    def _extract_id(doc: Any) -> str:
        meta = getattr(doc, "metadata", {}) or {}
        if meta.get("identity_id"):
            return str(meta["identity_id"])
        content = getattr(doc, "page_content", "") or ""
        return content.replace("biometric_identity:", "", 1) or "unknown"

    def enroll(self, identity_id: str, embedding: np.ndarray) -> None:
        emb_list = np.asarray(embedding, dtype=np.float32).flatten().tolist()
        doc_id = str(identity_id)
        text = f"biometric_identity:{doc_id}"
        meta = {"identity_id": doc_id, "type": "facetrust_biometric"}

        if hasattr(self.vectorstore, "add_embeddings"):
            try:
                self.vectorstore.add_embeddings(
                    text_embeddings=[(text, emb_list)], metadatas=[meta], ids=[doc_id]
                )
                return
            except (TypeError, NotImplementedError):
                pass

        try:
            self.vectorstore.add_texts(
                texts=[text], metadatas=[meta], embeddings=[emb_list], ids=[doc_id]
            )
        except (TypeError, NotImplementedError):
            self.vectorstore.add_texts(texts=[text], metadatas=[meta], ids=[doc_id])

    def get(self, identity_id: str) -> Optional[np.ndarray]:
        return None

    def delete(self, identity_id: str) -> bool:
        if hasattr(self.vectorstore, "delete"):
            try:
                self.vectorstore.delete(ids=[str(identity_id)])
                return True
            except Exception:
                return False
        return False

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.40,
    ) -> List[MatchResult]:
        emb_list = np.asarray(query_embedding, dtype=np.float32).flatten().tolist()

        if hasattr(self.vectorstore, "similarity_search_by_vector_with_relevance_scores"):
            results = self.vectorstore.similarity_search_by_vector_with_relevance_scores(
                emb_list, k=top_k
            )
            return self._filter_scored(results, threshold, convert_distance=False)

        if hasattr(self.vectorstore, "similarity_search_by_vector_with_score"):
            results = self.vectorstore.similarity_search_by_vector_with_score(emb_list, k=top_k)
            return self._filter_scored(results, threshold, convert_distance=self.score_is_distance)

        if hasattr(self.vectorstore, "similarity_search_by_vector"):
            logger.warning(
                "VectorStore %s lacks scored search; returning unscored top_k results.",
                type(self.vectorstore).__name__,
            )
            docs = self.vectorstore.similarity_search_by_vector(emb_list, k=top_k)
            return [
                MatchResult(identity_id=self._extract_id(d), similarity=1.0, rank=i)
                for i, d in enumerate(docs, start=1)
            ]

        return []

    def _filter_scored(
        self,
        results: Iterable[Tuple[Any, float]],
        threshold: float,
        convert_distance: bool,
    ) -> List[MatchResult]:
        matches: List[MatchResult] = []
        for rank, (doc, raw) in enumerate(results, start=1):
            score = float(raw)
            if convert_distance:
                score = max(-1.0, min(1.0, 1.0 - (score * score) / 2.0))
            if score >= threshold:
                matches.append(
                    MatchResult(
                        identity_id=self._extract_id(doc),
                        similarity=round(score, 4),
                        rank=rank,
                    )
                )
        return matches

    def count(self) -> int:
        return len(self.vectorstore) if hasattr(self.vectorstore, "__len__") else -1
