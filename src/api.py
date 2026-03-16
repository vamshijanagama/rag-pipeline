"""
FastAPI service exposing the RAG pipeline as a REST + streaming endpoint.
Author: Vamshi Krishna Janagama
"""
from __future__ import annotations
import logging, os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from pipeline import RAGConfig, RAGPipeline

log = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise RAG API",
    version="1.0.0",
    description="Production RAG pipeline — FAISS + LLM",
)

_pipeline: Optional[RAGPipeline] = None

def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        cfg = RAGConfig(
            llm_model=os.getenv("LLM_MODEL", "gpt-4"),
            embedding_model=os.getenv("EMBED_MODEL", "text-embedding-ada-002"),
        )
        index_path = os.getenv("INDEX_PATH", "artifacts/index")
        try:
            _pipeline = RAGPipeline.load(index_path, cfg)
            log.info("Loaded index from %s", index_path)
        except Exception:
            _pipeline = RAGPipeline(cfg)
            log.warning("No saved index found — starting fresh")
    return _pipeline


# ── Schemas ───────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    texts:     List[str]
    metadatas: Optional[List[dict]] = None

class QueryRequest(BaseModel):
    question: str
    stream:   bool = False

class QueryResponse(BaseModel):
    answer:     str
    sources:    List[str]
    scores:     List[float]
    latency_ms: float


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.post("/ingest", summary="Index new documents")
async def ingest(req: IngestRequest):
    pipe  = get_pipeline()
    count = pipe.ingest(req.texts, req.metadatas)
    return {"indexed": count, "total": len(pipe.store._docs)}


@app.post("/query", response_model=QueryResponse, summary="Ask a question")
async def query(req: QueryRequest):
    pipe = get_pipeline()
    if not pipe.store._docs:
        raise HTTPException(400, "Index is empty — ingest documents first")
    if req.stream:
        return StreamingResponse(
            pipe.stream_query(req.question), media_type="text/event-stream"
        )
    result = pipe.query(req.question)
    return QueryResponse(
        answer=result.answer,
        sources=[d.page_content[:120] + "…" for d in result.documents],
        scores=result.scores,
        latency_ms=result.latency_ms,
    )


@app.post("/save", summary="Persist index to disk")
async def save():
    path = os.getenv("INDEX_PATH", "artifacts/index")
    get_pipeline().save(path)
    return {"saved_to": path}


@app.get("/health")
async def health():
    pipe = get_pipeline()
    return {"status": "ok", "indexed_docs": len(pipe.store._docs)}
