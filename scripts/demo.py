"""
Demo script — run the full RAG pipeline end-to-end.
Usage:
    export OPENAI_API_KEY=your_key
    python scripts/demo.py

Author: Vamshi Krishna Janagama
"""
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline import RAGConfig, RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SAMPLE_DOCUMENTS = [
    "PySpark is an Apache Spark Python API. It enables large-scale data processing "
    "using DataFrames, SQL, and MLlib for distributed machine learning.",

    "Retrieval-Augmented Generation (RAG) combines information retrieval with "
    "language model generation. Documents are embedded into a vector space and "
    "retrieved via cosine similarity before being passed to an LLM as context.",

    "FAISS (Facebook AI Similarity Search) is a library for efficient similarity "
    "search and clustering of dense vectors. It supports IVF, HNSW, and Flat indexes "
    "and scales to billions of vectors.",

    "LangChain provides composable primitives for building LLM applications including "
    "chains, agents, document loaders, text splitters, and vector store integrations.",

    "XGBoost is a gradient boosting framework optimised for speed and accuracy. "
    "It supports regularisation, handles missing values, and runs on distributed systems.",

    "LightGBM uses a leaf-wise tree growth strategy that outperforms level-wise "
    "methods. It is faster to train and uses less memory than XGBoost on large datasets.",

    "MLflow is an open-source platform for managing the ML lifecycle including "
    "experiment tracking, model registry, and deployment.",

    "SHAP (SHapley Additive exPlanations) provides consistent feature importance scores "
    "grounded in cooperative game theory for any machine learning model.",

    "Isolation Forest detects anomalies by isolating observations using random "
    "partitioning. Anomalies require fewer splits and therefore have shorter path lengths.",

    "The Population Stability Index (PSI) measures how much a distribution has "
    "shifted between a reference and current dataset. PSI > 0.2 indicates significant drift.",
]


def main():
    print("\n" + "=" * 60)
    print("  Enterprise RAG Pipeline — Demo")
    print("  Author: Vamshi Krishna Janagama")
    print("=" * 60 + "\n")

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("[WARNING] OPENAI_API_KEY not set — using mock mode\n")
        _run_mock_demo()
        return

    config = RAGConfig(
        chunk_size=256,
        chunk_overlap=32,
        top_k=3,
        index_type="Flat",   # use Flat for small demo corpus
    )

    pipeline = RAGPipeline(config)

    # Ingest
    print("Step 1 — Ingesting documents...")
    n = pipeline.ingest(SAMPLE_DOCUMENTS)
    print(f"  Indexed {n} chunks\n")

    # Query
    questions = [
        "How does FAISS handle large-scale similarity search?",
        "What is the difference between XGBoost and LightGBM?",
        "How does Isolation Forest detect anomalies?",
        "What does MLflow do for machine learning?",
    ]

    for q in questions:
        print(f"Q: {q}")
        result = pipeline.query(q)
        print(f"A: {result.answer}")
        print(f"   Sources: {len(result.documents)}  Latency: {result.latency_ms}ms\n")

    # Save
    pipeline.save("artifacts/demo_index")
    print("Index saved to artifacts/demo_index")


def _run_mock_demo():
    """Demo without API key — shows retrieval only."""
    from pipeline import RAGConfig, FAISSVectorStore
    from langchain.schema import Document
    import numpy as np

    print("Running in MOCK mode (no LLM calls)\n")

    # Simulate embeddings with random vectors
    class MockEmbedder:
        def embed_documents(self, texts):
            return [np.random.rand(1536).tolist() for _ in texts]
        def embed_query(self, text):
            return np.random.rand(1536).tolist()

    cfg   = RAGConfig(index_type="Flat")
    store = FAISSVectorStore(cfg)
    store._embedder = MockEmbedder()

    docs = [Document(page_content=t, metadata={"id": str(i)})
            for i, t in enumerate(SAMPLE_DOCUMENTS)]
    n = store.add_documents(docs)
    print(f"Indexed {n} documents\n")

    results = store.mmr_search("anomaly detection with isolation forest", k=3)
    print("Top-3 MMR results for 'anomaly detection with isolation forest':")
    for i, (doc, score) in enumerate(results):
        print(f"  [{i+1}] score={score:.4f}  {doc.page_content[:80]}...")

    print("\nDemo complete — set OPENAI_API_KEY to enable full LLM generation")


if __name__ == "__main__":
    main()
