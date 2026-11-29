"""
LangChain Native Integration: Direct Overrides of LangChain Embeddings and VectorStore.
Allows developers to use FaceTrust straight inside LangChain pipelines and any vendor
vector database (Chroma, Qdrant, Pinecone, FAISS, Milvus, Weaviate, pgvector).
"""

from typing import Any, Callable, Iterable, List, Optional, Tuple, Union
import numpy as np

# Safe fallback imports for environments where langchain_core is not yet installed
try:
    from langchain_core.embeddings import Embeddings as _LangChainEmbeddings
    from langchain_core.vectorstores import VectorStore as _LangChainVectorStore
    from langchain_core.documents import Document
except ImportError:
    from abc import ABC, abstractmethod

    class _LangChainEmbeddings(ABC):
        @abstractmethod
        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            pass

        @abstractmethod
        def embed_query(self, text: str) -> List[float]:
            pass

    class _LangChainVectorStore(ABC):
        @abstractmethod
        def add_texts(
            self, texts: Iterable[str], metadatas: Optional[List[dict]] = None, **kwargs: Any
        ) -> List[str]:
            pass

        @abstractmethod
        def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> List[Any]:
            pass

    class Document:
        def __init__(self, page_content: str, metadata: Optional[dict] = None):
            self.page_content = page_content
            self.metadata = metadata or {}


from facetrust.backends.storage.langchain import (
    insert_vectors_into_store,
    search_vectorstore_by_vector,
)
from facetrust.core.client import FaceTrust
from facetrust.core.types import MatchResult


class FaceTrustEmbeddings(_LangChainEmbeddings):
    """
    Direct override of LangChain's Embeddings interface powered by FaceTrust ArcFace 512-D.
    Allows ANY LangChain VectorStore (Chroma, Qdrant, Pinecone, FAISS) to be initialized
    straight with biometric face embeddings.

    Usage:
        >>> from facetrust import FaceTrustEmbeddings
        >>> from langchain_community.vectorstores import Chroma
        >>> db = Chroma(embedding_function=FaceTrustEmbeddings())
    """

    def __init__(self, facetrust: Optional[FaceTrust] = None, **kwargs):
        self._auth = facetrust or FaceTrust(**kwargs)

    def embed_image(
        self,
        image: Union[str, bytes, np.ndarray, Any],
        require_liveness: bool = False,
    ) -> List[float]:
        """Extracts 512-D ArcFace normalized embedding for a single image."""
        emb = self._auth.get_embedding(image, require_liveness=require_liveness)
        return emb.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embeds a list of image file paths or Base64 strings.
        Implements LangChain Embeddings.embed_documents contract.
        """
        embeddings: List[List[float]] = []
        for text in texts:
            embeddings.append(self.embed_image(text))
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """
        Embeds a probe image file path or Base64 string.
        Implements LangChain Embeddings.embed_query contract.
        """
        return self.embed_image(text)


class FaceVectorStore(_LangChainVectorStore):
    """
    Direct override of LangChain's VectorStore for Biometric Face Authentication.
    Wraps and extends any underlying LangChain vector database with face-specific methods.

    Usage:
        >>> from facetrust import FaceVectorStore
        >>> from langchain_community.vectorstores import FAISS
        >>> base_store = FAISS(...)
        >>> face_store = FaceVectorStore(base_store)
        >>> face_store.add_faces(images=["alice.jpg"], ids=["alice"])
        >>> matches = face_store.similarity_search_by_face("probe.jpg", k=1)
    """

    def __init__(
        self,
        vectorstore: Any,
        facetrust: Optional[FaceTrust] = None,
        score_is_distance: bool = False,
        **kwargs,
    ):
        self.vectorstore = vectorstore
        self._auth = facetrust or FaceTrust(**kwargs)
        self.score_is_distance = score_is_distance

    # --- Overridden LangChain VectorStore Core Methods ---

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Overrides LangChain add_texts by routing to the underlying vector store."""
        return self.vectorstore.add_texts(texts=texts, metadatas=metadatas, **kwargs)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> List[Any]:
        """Overrides LangChain similarity_search by embedding query image path."""
        emb = self._auth.get_embedding(query).tolist()
        return self.similarity_search_by_vector(emb, k=k, **kwargs)

    def similarity_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        **kwargs: Any,
    ) -> List[Any]:
        """Overrides LangChain similarity_search_by_vector."""
        if hasattr(self.vectorstore, "similarity_search_by_vector"):
            return self.vectorstore.similarity_search_by_vector(embedding, k=k, **kwargs)
        raise NotImplementedError("Underlying vectorstore does not support similarity_search_by_vector.")

    # --- Direct Biometric Extension Methods ---

    def add_faces(
        self,
        images: List[Union[str, bytes, np.ndarray, Any]],
        ids: List[str],
        metadatas: Optional[List[dict]] = None,
        require_liveness: bool = True,
    ) -> List[str]:
        """
        Directly enrolls face images with automatic anti-spoofing verification
        and 512-D ArcFace embedding extraction straight into the vector store.
        """
        metadatas = metadatas or [{} for _ in images]
        embeddings: List[List[float]] = []
        texts: List[str] = []
        doc_ids: List[str] = []

        for idx, (img, identity_id) in enumerate(zip(images, ids)):
            emb = self._auth.get_embedding(img, require_liveness=require_liveness)
            embeddings.append(emb.tolist())
            texts.append(f"biometric_identity:{identity_id}")
            doc_ids.append(str(identity_id))

            # Enrich metadata
            metadatas[idx].update({
                "identity_id": str(identity_id),
                "biometric_type": "face",
                "embedding_dim": len(emb),
            })

        insert_vectors_into_store(
            vectorstore=self.vectorstore,
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=doc_ids,
        )
        return doc_ids

    def similarity_search_by_face(
        self,
        probe_image: Union[str, bytes, np.ndarray, Any],
        k: int = 1,
        threshold: float = 0.40,
        require_liveness: bool = True,
    ) -> List[MatchResult]:
        """
        Searches the vector store using a probe face image directly.
        Returns top-k MatchResult instances exceeding the threshold.
        """
        emb = self._auth.get_embedding(probe_image, require_liveness=require_liveness)
        return search_vectorstore_by_vector(
            vectorstore=self.vectorstore,
            emb_list=emb.tolist(),
            top_k=k,
            threshold=threshold,
            score_is_distance=self.score_is_distance,
        )
