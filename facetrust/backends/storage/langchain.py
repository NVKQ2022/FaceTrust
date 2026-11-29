"""
LangChain VectorStore Adapter: Enables FaceTrust to connect with 50+ vector database
providers (Pinecone, Qdrant, Chroma, Milvus, Weaviate, FAISS, pgvector, Redis, OpenSearch)
by leveraging existing LangChain VectorStore instances.
"""

import logging
from typing import Any, Iterable, List, Optional, Tuple
import numpy as np

from facetrust.backends.base.storage import BaseStorage
from facetrust.core.registry import ModelRegistry
from facetrust.core.types import MatchResult

logger = logging.getLogger("facetrust.storage.langchain")


def extract_identity_id(doc: Any) -> str:
    """Extracts the FaceTrust identity_id from a LangChain Document."""
    metadata = getattr(doc, "metadata", {}) or {}
    if metadata.get("identity_id"):
        return str(metadata["identity_id"])
    content = getattr(doc, "page_content", "") or ""
    if content.startswith("biometric_identity:"):
        return content.replace("biometric_identity:", "", 1)
    return "unknown"


def insert_vectors_into_store(
    vectorstore: Any,
    texts: List[str],
    embeddings: List[List[float]],
    metadatas: List[dict],
    ids: List[str],
) -> None:
    """Inserts precomputed biometric vectors into any LangChain VectorStore."""
    if hasattr(vectorstore, "add_embeddings"):
        try:
            vectorstore.add_embeddings(
                text_embeddings=list(zip(texts, embeddings)),
                metadatas=metadatas,
                ids=ids,
            )
            return
        except (TypeError, NotImplementedError):
            pass

    if hasattr(vectorstore, "add_texts"):
        try:
            vectorstore.add_texts(
                texts=texts,
                metadatas=metadatas,
                embeddings=embeddings,
                ids=ids,
            )
            return
        except (TypeError, NotImplementedError):
            pass

        vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return

    raise NotImplementedError(
        f"VectorStore {type(vectorstore).__name__} supports neither add_embeddings nor add_texts."
    )


def search_vectorstore_by_vector(
    vectorstore: Any,
    emb_list: List[float],
    top_k: int = 1,
    threshold: float = 0.40,
    score_is_distance: bool = False,
) -> List[MatchResult]:
    """
    Shared similarity search across LangChain VectorStore scoring variants.
    Converts distance metrics to cosine-compatible similarity when `score_is_distance=True`.
    """

    def _to_similarity(raw_score: float) -> float:
        if score_is_distance:
            # L2 distance on unit-normalized vectors: sim = 1 - (d^2 / 2)
            return max(-1.0, min(1.0, 1.0 - (raw_score * raw_score) / 2.0))
        return raw_score

    def _format_scored(results: Iterable[Tuple[Any, float]], already_relevance: bool) -> List[MatchResult]:
        matches: List[MatchResult] = []
        for rank_idx, (doc, raw_score) in enumerate(results, start=1):
            sim = float(raw_score) if already_relevance else _to_similarity(float(raw_score))
            if sim >= threshold:
                matches.append(
                    MatchResult(
                        identity_id=extract_identity_id(doc),
                        similarity=round(sim, 4),
                        rank=rank_idx,
                    )
                )
        return matches

    if hasattr(vectorstore, "similarity_search_by_vector_with_relevance_scores"):
        scored = vectorstore.similarity_search_by_vector_with_relevance_scores(emb_list, k=top_k)
        return _format_scored(scored, already_relevance=True)

    if hasattr(vectorstore, "similarity_search_by_vector_with_score"):
        scored = vectorstore.similarity_search_by_vector_with_score(emb_list, k=top_k)
        return _format_scored(scored, already_relevance=False)

    if hasattr(vectorstore, "similarity_search_by_vector"):
        logger.warning(
            "VectorStore %s does not expose scored vector search; returning unscored top_k results.",
            type(vectorstore).__name__,
        )
        docs = vectorstore.similarity_search_by_vector(emb_list, k=top_k)
        return [
            MatchResult(
                identity_id=extract_identity_id(doc),
                similarity=1.0,
                rank=rank_idx,
            )
            for rank_idx, doc in enumerate(docs, start=1)
        ]

    return []


@ModelRegistry.register_storage("langchain")
class LangChainVectorStoreAdapter(BaseStorage):
    """
    Adapter pattern mapping FaceTrust 512-D biometric face embeddings
    into any LangChain VectorStore implementation.
    """

    def __init__(self, vectorstore: Any, score_is_distance: bool = False, **kwargs):
        self.vectorstore = vectorstore
        self.score_is_distance = score_is_distance

    def enroll(self, identity_id: str, embedding: np.ndarray) -> None:
        emb_list = np.asarray(embedding, dtype=np.float32).flatten().tolist()
        doc_id = str(identity_id)
        metadata = {"identity_id": doc_id, "type": "facetrust_biometric"}
        insert_vectors_into_store(
            vectorstore=self.vectorstore,
            texts=[f"biometric_identity:{doc_id}"],
            embeddings=[emb_list],
            metadatas=[metadata],
            ids=[doc_id],
        )

    def get(self, identity_id: str) -> Optional[np.ndarray]:
        return None

    def delete(self, identity_id: str) -> bool:
        if hasattr(self.vectorstore, "delete"):
            try:
                self.vectorstore.delete(ids=[str(identity_id)])
                return True
            except Exception:
                pass
        return False

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.40,
    ) -> List[MatchResult]:
        emb_list = np.asarray(query_embedding, dtype=np.float32).flatten().tolist()
        return search_vectorstore_by_vector(
            vectorstore=self.vectorstore,
            emb_list=emb_list,
            top_k=top_k,
            threshold=threshold,
            score_is_distance=self.score_is_distance,
        )

    def count(self) -> int:
        if hasattr(self.vectorstore, "__len__"):
            return len(self.vectorstore)
        return -1
