"""Unit + integration tests for the RAG pipeline."""
import pytest
import numpy as np
from unittest.mock import patch
from langchain.schema import Document
from src.pipeline import RAGConfig, FAISSVectorStore
from src.evaluator import RAGEvaluator


@pytest.fixture
def config():
    return RAGConfig(index_type="Flat", top_k=3, chunk_size=100, batch_size=10)


class TestFAISSVectorStore:
    @patch("src.pipeline.OpenAIEmbeddings")
    def test_add_and_mmr_search(self, MockEmbed, config):
        MockEmbed.return_value.embed_documents.return_value = [
            np.random.rand(1536).tolist() for _ in range(5)
        ]
        MockEmbed.return_value.embed_query.return_value = np.random.rand(1536).tolist()
        store = FAISSVectorStore(config)
        docs = [Document(page_content=f"document {i}", metadata={"id": str(i)}) for i in range(5)]
        store.add_documents(docs)
        assert len(store._docs) == 5
        assert store._index.ntotal == 5
        results = store.mmr_search("test query", k=3)
        assert len(results) == 3
        assert len(set(r[0].page_content for r in results)) == 3


class TestRAGEvaluator:
    def test_mrr_perfect(self):
        ev = RAGEvaluator.__new__(RAGEvaluator)
        assert ev.mrr([["a", "b"]], [["a"]]) == pytest.approx(1.0)

    def test_mrr_second_rank(self):
        ev = RAGEvaluator.__new__(RAGEvaluator)
        assert ev.mrr([["x", "a"]], [["a"]]) == pytest.approx(0.5)

    def test_mrr_miss(self):
        ev = RAGEvaluator.__new__(RAGEvaluator)
        assert ev.mrr([["x", "y"]], [["a"]]) == pytest.approx(0.0)

    def test_ndcg_perfect(self):
        ev = RAGEvaluator.__new__(RAGEvaluator)
        assert ev.ndcg_at_k([["a", "b"]], [["a", "b"]], k=2) == pytest.approx(1.0, abs=0.01)

    def test_precision_recall_f1(self):
        ev = RAGEvaluator.__new__(RAGEvaluator)
        p, r, f = ev.precision_recall_f1([["a", "b", "c", "d", "e"]], [["a", "b"]], k=5)
        assert p == pytest.approx(0.4)
        assert r == pytest.approx(1.0)
        assert f == pytest.approx(2 * 0.4 * 1.0 / 1.4, abs=0.01)
