"""
Enterprise RAG Pipeline — Core retrieval-augmented generation engine.
Author: Vamshi Krishna Janagama | github.com/vamshijanagama
"""
from __future__ import annotations
import logging, time, pickle, os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import faiss
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain.schema import Document, HumanMessage
from langchain.text_splitter import RecursiveCharacterTextSplitter

log = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    embedding_model: str        = "text-embedding-ada-002"
    llm_model: str              = "gpt-4"
    chunk_size: int             = 512
    chunk_overlap: int          = 64
    top_k: int                  = 5
    mmr_lambda: float           = 0.7
    similarity_threshold: float = 0.72
    max_tokens: int             = 1024
    temperature: float          = 0.1
    batch_size: int             = 256
    index_type: str             = "IVF"
    nlist: int                  = 100
    nprobe: int                 = 10


@dataclass
class RetrievalResult:
    query:        str
    documents:    List[Document]
    scores:       List[float]
    answer:       str
    latency_ms:   float
    metadata:     Dict = field(default_factory=dict)


class FAISSVectorStore:
    DIM = 1536

    def __init__(self, config: RAGConfig):
        self.cfg       = config
        self._embedder = OpenAIEmbeddings(model=config.embedding_model)
        self._index    = self._build_index()
        self._docs: List[Document] = []

    def _build_index(self) -> faiss.Index:
        if self.cfg.index_type == "Flat":
            return faiss.IndexFlatIP(self.DIM)
        if self.cfg.index_type == "IVF":
            q   = faiss.IndexFlatIP(self.DIM)
            idx = faiss.IndexIVFFlat(q, self.DIM, self.cfg.nlist, faiss.METRIC_INNER_PRODUCT)
            idx.nprobe = self.cfg.nprobe
            return idx
        if self.cfg.index_type == "HNSW":
            return faiss.IndexHNSWFlat(self.DIM, 32, faiss.METRIC_INNER_PRODUCT)
        raise ValueError(f"Unknown index_type: {self.cfg.index_type}")

    def add_documents(self, docs: List[Document]) -> int:
        added = 0
        for batch in self._batch(docs, self.cfg.batch_size):
            vecs = np.array(
                self._embedder.embed_documents([d.page_content for d in batch]),
                dtype=np.float32,
            )
            faiss.normalize_L2(vecs)
            if self.cfg.index_type == "IVF" and not self._index.is_trained:
                self._index.train(vecs)
            self._index.add(vecs)
            self._docs.extend(batch)
            added += len(batch)
        return added

    def mmr_search(self, query: str, k: int = 5, fetch_k: int = 20) -> List[Tuple[Document, float]]:
        q_vec              = self._embed_query(query)
        scores, ids        = self._index.search(q_vec, min(fetch_k, len(self._docs)))
        candidates         = [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]
        selected, sel_vecs = [], []
        lam                = self.cfg.mmr_lambda

        for _ in range(min(k, len(candidates))):
            best_id, best_mmr = -1, -np.inf
            sel_ids = [x[0] for x in selected]
            for doc_id, rel in candidates:
                if doc_id in sel_ids:
                    continue
                red = max((float(np.dot(self._doc_vec(doc_id), v)) for v in sel_vecs), default=0.0)
                mmr = lam * rel - (1 - lam) * red
                if mmr > best_mmr:
                    best_mmr, best_id = mmr, doc_id
            if best_id == -1:
                break
            rel = next(s for d, s in candidates if d == best_id)
            selected.append((best_id, rel))
            sel_vecs.append(self._doc_vec(best_id))

        return [(self._docs[i], s) for i, s in selected]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self._index, f"{path}/index.faiss")
        with open(f"{path}/docs.pkl", "wb") as f:
            pickle.dump(self._docs, f)

    @classmethod
    def load(cls, path: str, config: RAGConfig) -> "FAISSVectorStore":
        store = cls(config)
        store._index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/docs.pkl", "rb") as f:
            store._docs = pickle.load(f)
        return store

    def _embed_query(self, q: str) -> np.ndarray:
        v = np.array([self._embedder.embed_query(q)], dtype=np.float32)
        faiss.normalize_L2(v)
        return v

    def _doc_vec(self, doc_id: int) -> np.ndarray:
        v = np.zeros(self.DIM, dtype=np.float32)
        self._index.reconstruct(doc_id, v)
        faiss.normalize_L2(v.reshape(1, -1))
        return v

    @staticmethod
    def _batch(items: list, n: int) -> Generator:
        for i in range(0, len(items), n):
            yield items[i : i + n]


SYSTEM_PROMPT = """You are an enterprise assistant. Answer using ONLY the context below.
If context is insufficient state that clearly — never hallucinate.

Context:
{context}
"""

class RAGPipeline:
    def __init__(self, config: Optional[RAGConfig] = None):
        self.cfg   = config or RAGConfig()
        self.store = FAISSVectorStore(self.cfg)
        self.llm   = ChatOpenAI(model_name=self.cfg.llm_model,
                                temperature=self.cfg.temperature,
                                max_tokens=self.cfg.max_tokens)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
        )

    def ingest(self, texts: List[str], metadatas: Optional[List[Dict]] = None) -> int:
        docs   = [Document(page_content=t, metadata=m or {})
                  for t, m in zip(texts, metadatas or [{}] * len(texts))]
        chunks = self.splitter.split_documents(docs)
        return self.store.add_documents(chunks)

    def query(self, question: str) -> RetrievalResult:
        t0      = time.perf_counter()
        results = self.store.mmr_search(question, k=self.cfg.top_k)
        docs    = [r[0] for r in results]
        scores  = [r[1] for r in results]
        ctx     = "\n\n---\n\n".join(f"[{i+1}] {d.page_content}" for i, d in enumerate(docs))
        prompt  = SYSTEM_PROMPT.format(context=ctx) + f"\n\nQuestion: {question}"
        answer  = self.llm([HumanMessage(content=prompt)]).content
        ms      = round((time.perf_counter() - t0) * 1000, 2)
        return RetrievalResult(query=question, documents=docs,
                               scores=scores, answer=answer, latency_ms=ms)

    def save(self, path: str) -> None:
        self.store.save(path)

    @classmethod
    def load(cls, path: str, config: Optional[RAGConfig] = None) -> "RAGPipeline":
        p = cls(config)
        p.store = FAISSVectorStore.load(path, p.cfg)
        return p
