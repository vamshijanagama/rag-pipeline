"""
RAG Evaluation Framework — MRR, NDCG, Precision/Recall, Faithfulness scoring.
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import json, logging
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage

log = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    mrr:             float
    ndcg_at_k:       float
    precision_at_k:  float
    recall_at_k:     float
    f1:              float
    faithfulness:    float
    avg_latency_ms:  float


class RAGEvaluator:
    """
    Comprehensive RAG evaluation covering:
    - Retrieval quality  : MRR, NDCG@k, Precision@k, Recall@k
    - Generation quality : Faithfulness (LLM-as-judge), Answer relevance
    """

    def __init__(self, llm_model: str = "gpt-4"):
        self.llm = ChatOpenAI(model_name=llm_model, temperature=0)

    # ── retrieval metrics ─────────────────────────────────────────────────

    def mrr(self, retrieved_ids: List[List[str]], relevant_ids: List[List[str]]) -> float:
        rrs = []
        for ret, rel in zip(retrieved_ids, relevant_ids):
            rel_set = set(rel)
            rr = next((1 / (i + 1) for i, r in enumerate(ret) if r in rel_set), 0.0)
            rrs.append(rr)
        return float(np.mean(rrs))

    def ndcg_at_k(self, retrieved_ids: List[List[str]],
                  relevant_ids: List[List[str]], k: int = 10) -> float:
        scores = []
        for ret, rel in zip(retrieved_ids, relevant_ids):
            rel_set   = set(rel)
            dcg       = sum(1 / np.log2(i + 2) for i, r in enumerate(ret[:k]) if r in rel_set)
            ideal_hits = min(len(rel_set), k)
            idcg      = sum(1 / np.log2(i + 2) for i in range(ideal_hits))
            scores.append(dcg / idcg if idcg > 0 else 0.0)
        return float(np.mean(scores))

    def precision_recall_f1(self, retrieved_ids: List[List[str]],
                             relevant_ids: List[List[str]], k: int = 5):
        ps, rs = [], []
        for ret, rel in zip(retrieved_ids, relevant_ids):
            rel_set   = set(rel)
            hits      = sum(1 for r in ret[:k] if r in rel_set)
            ps.append(hits / k)
            rs.append(hits / len(rel_set) if rel_set else 0.0)
        p = float(np.mean(ps))
        r = float(np.mean(rs))
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f

    # ── faithfulness scoring ───────────────────────────────────────────────

    FAITHFULNESS_PROMPT = """You are an impartial judge evaluating RAG faithfulness.

Question: {question}
Context: {context}
Answer: {answer}

Score 0-10: Does the answer contain ONLY information from the context?
Penalise hallucinations heavily.
Return JSON: {{"score": <int>, "reason": "<one sentence>"}}"""

    def faithfulness_score(self, question: str, context: str, answer: str) -> float:
        prompt = self.FAITHFULNESS_PROMPT.format(
            question=question, context=context, answer=answer
        )
        raw = self.llm([HumanMessage(content=prompt)]).content
        try:
            return json.loads(raw)["score"] / 10.0
        except Exception:
            log.warning("Could not parse faithfulness score from: %s", raw)
            return 0.0

    # ── full suite ────────────────────────────────────────────────────────

    def evaluate(self, results, ground_truth: List[Dict]) -> EvalMetrics:
        """
        results      : list of RetrievalResult objects
        ground_truth : list of dicts with keys 'relevant_doc_ids', 'answer'
        """
        ret_ids  = [[d.metadata.get("id", "") for d in r.documents] for r in results]
        rel_ids  = [g["relevant_doc_ids"] for g in ground_truth]
        p, rc, f = self.precision_recall_f1(ret_ids, rel_ids)

        faith_scores = [
            self.faithfulness_score(
                r.query,
                " ".join(d.page_content for d in r.documents),
                r.answer,
            )
            for r in results
        ]

        return EvalMetrics(
            mrr=self.mrr(ret_ids, rel_ids),
            ndcg_at_k=self.ndcg_at_k(ret_ids, rel_ids),
            precision_at_k=p,
            recall_at_k=rc,
            f1=f,
            faithfulness=float(np.mean(faith_scores)),
            avg_latency_ms=float(np.mean([r.latency_ms for r in results])),
        )
