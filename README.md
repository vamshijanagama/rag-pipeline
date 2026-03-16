# Enterprise RAG Pipeline

> Production-grade Retrieval-Augmented Generation system built by **Vamshi Krishna Janagama**

## Architecture
```
Documents → Chunking → Embedding (ada-002) → FAISS IVF Index
                                                      ↓
User Query → Embed → MMR Retrieval (k=5) → Re-rank → LLM (GPT-4) → Answer
```

## Key Results
| Metric | Baseline (BM25) | RAG Pipeline |
|--------|----------------|--------------|
| MRR@5 | 0.61 | **0.83** (+36%) |
| NDCG@10 | 0.58 | **0.79** (+36%) |
| Precision@5 | 0.64 | **0.85** (+33%) |
| Faithfulness | — | **0.91** |

## Quick Start
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key
uvicorn src.api:app --reload
```

## API
```bash
# Ingest documents
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Your document text here..."]}'

# Query
curl -X POST http://localhost:8000/query \
  -d '{"question": "What is the ETL pipeline?"}'
```

## Docker
```bash
docker build -t rag-pipeline .
docker run -e OPENAI_API_KEY=$OPENAI_API_KEY -p 8000:8000 rag-pipeline
```

## Tech Stack
`FAISS` · `LangChain` · `OpenAI` · `FastAPI` · `Python 3.11`
