"""
Example: Using FaceTrust directly inside LangChain VectorStores
(Chroma, Qdrant, Pinecone, FAISS, Milvus, pgvector).
"""


def main():
    print("--- FaceTrust + LangChain Native Integration Demo ---")

    # =========================================================================
    # Pattern 1: Reuse LangChain's own VectorStore directly via FaceTrustEmbeddings
    # =========================================================================
    # from langchain_community.vectorstores import Chroma
    # from facetrust import FaceTrustEmbeddings
    #
    # db = Chroma(
    #     collection_name="employee_faces",
    #     embedding_function=FaceTrustEmbeddings(require_liveness=True),
    #     persist_directory="./chroma_db",
    # )
    # db.add_texts(texts=["id_alice.jpg", "id_bob.jpg"], ids=["emp_001", "emp_002"])
    # results = db.similarity_search_with_relevance_scores("probe.jpg", k=1)

    # =========================================================================
    # Pattern 2: Plug any existing LangChain VectorStore into FaceTrust(storage=...)
    # =========================================================================
    # from facetrust import FaceTrust
    #
    # auth = FaceTrust(storage=db)
    # auth.enroll("emp_001", "id_alice.jpg")
    # matches = auth.identify("security_cam_capture.jpg", top_k=1, threshold=0.40)

    print("LangChain integration patterns ready!")


if __name__ == "__main__":
    main()
