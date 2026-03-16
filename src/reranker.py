"""
Re-ranker — Cross-encoder scoring to re-order top-k retrieved docs.
Author: Vamshi Krishna Janagama | github.com/vamshijanagama
"""
from __future__ import annotations
import logging
from typing import List, Tuple

from langchain.schema import Document

log = logging.getLogger(__name__)


class KeywordReranker:
    """
    Lightweight keyword-overlap re-ranker (no external model needed).
    Scores each document by term frequency of query tokens.
    Use as a fast fallback or complement to embedding similarity.
    """

    def __init__(self, top_k: int = 5):
        self.top_k = top_k

    def rerank(
        self,
        query: str,
        docs_with_scores: List[Tuple[Document, float]],
        alpha: float = 0.6,
    ) -> List[Tuple[Document, float]]:
        """
        Final score = alpha * embedding_score + (1-alpha) * keyword_score
        alpha: weight for embedding similarity (default 0.6)
        """
        q_tokens = set(query.lower().split())

        reranked = []
        for doc, emb_score in docs_with_scores:
            text   = doc.page_content.lower()
            tokens = text.split()
            if not tokens:
                reranked.append((doc, emb_score))
                continue
            hits     = sum(1 for t in tokens if t in q_tokens)
            kw_score = hits / len(tokens) * 10   # normalise to ~[0,1]
            kw_score = min(kw_score, 1.0)
            combined = alpha * emb_score + (1 - alpha) * kw_score
            reranked.append((doc, combined))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[: self.top_k]


class BM25Reranker:
    """
    BM25 re-ranker — classic probabilistic term-frequency model.
    k1=1.5, b=0.75 (standard defaults).
    """

    def __init__(self, top_k: int = 5, k1: float = 1.5, b: float = 0.75):
        self.top_k = top_k
        self.k1    = k1
        self.b     = b

    def _tokenize(self, text: str) -> List[str]:
        import re
        return re.findall(r"\b\w+\b", text.lower())

    def rerank(
        self,
        query: str,
        docs_with_scores: List[Tuple[Document, float]],
        alpha: float = 0.5,
    ) -> List[Tuple[Document, float]]:
        import math

        corpus   = [self._tokenize(d.page_content) for d, _ in docs_with_scores]
        q_tokens = self._tokenize(query)
        avgdl    = sum(len(d) for d in corpus) / max(len(corpus), 1)
        N        = len(corpus)

        # document frequency
        df = {}
        for doc_tokens in corpus:
            for t in set(doc_tokens):
                df[t] = df.get(t, 0) + 1

        scored = []
        for i, (doc, emb_score) in enumerate(docs_with_scores):
            tokens = corpus[i]
            dl     = len(tokens)
            tf     = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1

            bm25 = 0.0
            for qt in q_tokens:
                if qt not in df:
                    continue
                idf = math.log((N - df[qt] + 0.5) / (df[qt] + 0.5) + 1)
                tfd = tf.get(qt, 0)
                num = tfd * (self.k1 + 1)
                den = tfd + self.k1 * (1 - self.b + self.b * dl / avgdl)
                bm25 += idf * num / den

            # normalise bm25 to [0,1]
            bm25_norm = min(bm25 / (len(q_tokens) * 3 + 1e-9), 1.0)
            combined  = alpha * emb_score + (1 - alpha) * bm25_norm
            scored.append((doc, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: self.top_k]
