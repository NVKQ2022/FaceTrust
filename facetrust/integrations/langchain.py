"""
LangChain Native Integration: Plugs FaceTrust ArcFace 512-D embeddings directly
into any LangChain VectorStore (Chroma, Qdrant, Pinecone, FAISS, Milvus, pgvector).
"""

from typing import Any, List, Optional, Union
import numpy as np

try:
    from langchain_core.embeddings import Embeddings as _LangChainEmbeddings
except ImportError:
    class _LangChainEmbeddings:  # type: ignore[no-redef]
        """Minimal fallback base when langchain-core is not installed."""


from facetrust.core.client import FaceTrust


class FaceTrustEmbeddings(_LangChainEmbeddings):
    """
    LangChain Embeddings override powered by FaceTrust (BlazeFace + MiniFASNet + ArcFace).
    Pass directly to any LangChain VectorStore so you can reuse LangChain natively.

    Usage:
        >>> from langchain_community.vectorstores import Chroma
        >>> from facetrust import FaceTrustEmbeddings
        >>> db = Chroma(embedding_function=FaceTrustEmbeddings())
        >>> db.add_texts(texts=["alice.jpg"], ids=["alice"])
        >>> db.similarity_search_with_relevance_scores("probe.jpg", k=1)
    """

    def __init__(
        self,
        facetrust: Optional[FaceTrust] = None,
        require_liveness: bool = False,
        **kwargs: Any,
    ):
        self._auth = facetrust or FaceTrust(**kwargs)
        self.require_liveness = require_liveness

    def embed_image(
        self,
        image: Union[str, bytes, np.ndarray, Any],
        require_liveness: Optional[bool] = None,
    ) -> List[float]:
        """Extracts a normalized 512-D ArcFace embedding for any image input."""
        check = self.require_liveness if require_liveness is None else require_liveness
        return self._auth.get_embedding(image, require_liveness=check).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of image paths, URLs, or Base64 strings."""
        embs = self._auth.get_embeddings_batch(texts, require_liveness=self.require_liveness)
        return [emb.tolist() for emb in embs]

    def embed_query(self, text: str) -> List[float]:
        """Embeds a single probe image path, URL, or Base64 string."""
        return self.embed_image(text)
