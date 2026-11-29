"""
Tests for FaceTrustEmbeddings overriding LangChain's Embeddings interface,
used directly inside any LangChain VectorStore without extra wrappers.
"""

from unittest.mock import MagicMock
import numpy as np

from facetrust.integrations.langchain import FaceTrustEmbeddings


def test_facetrust_embeddings_with_native_langchain_flow():
    mock_auth = MagicMock()
    dummy_vec = np.ones(512, dtype=np.float32)
    mock_auth.get_embedding.return_value = dummy_vec
    mock_auth.get_embeddings_batch.return_value = [dummy_vec, dummy_vec]

    embeddings = FaceTrustEmbeddings(facetrust=mock_auth, require_liveness=True)

    # 1. Single image query (embed_query)
    q_emb = embeddings.embed_query("probe.jpg")
    assert len(q_emb) == 512
    assert isinstance(q_emb, list)
    mock_auth.get_embedding.assert_called_with("probe.jpg", require_liveness=True)

    # 2. Batch documents (embed_documents uses get_embeddings_batch)
    doc_embs = embeddings.embed_documents(["alice.jpg", "bob.jpg"])
    assert len(doc_embs) == 2
    assert len(doc_embs[0]) == 512
    mock_auth.get_embeddings_batch.assert_called_with(
        ["alice.jpg", "bob.jpg"], require_liveness=True
    )

    # 3. Direct image override toggle
    embeddings.embed_image("raw.jpg", require_liveness=False)
    mock_auth.get_embedding.assert_called_with("raw.jpg", require_liveness=False)
