# VeriDoc
> Production RAG pipeline for grounded document intelligence.

VeriDoc is a production-grade retrieval-augmented generation system that serves 200k+ document corpora with hybrid retrieval, cross-encoder re-ranking, and hallucination guards. Built to prove answers, not just generate them.

## Architecture

```
Ingestion → Chunking (recursive + semantic + parent-child)
         → Embedding (text-embedding-3-large)
         → Qdrant (dense) + PostgreSQL (BM25)

Query    → Transform (HyDE + multi-query expansion)
         → Hybrid Retrieval (dense + BM25 + RRF fusion)  ← custom implementation
         → Re-rank (Cohere cross-encoder)
         → Hallucination Guard (NLI faithfulness + confidence threshold)
         → LLM Generation (Claude / GPT-4o) + citations
```

## What makes this different from tutorial RAG

| Feature | Tutorial RAG | VeriDoc |
|---|---|---|
| Chunking | Fixed character split | Recursive + semantic + parent-child |
| Retrieval | Dense only | Hybrid (dense + BM25 + RRF) |
| Ranking | Cosine similarity | Cross-encoder re-ranking |
| Failure handling | None | Confidence threshold + refusal |
| Evaluation | None | RAGAS harness + ablation studies |
| Observability | None | Per-query trace dashboard |

## Stack

- **Backend:** FastAPI, LlamaIndex, Python 3.11
- **Vector store:** Qdrant (HNSW index)
- **Full-text search:** PostgreSQL (BM25)
- **Embeddings:** OpenAI text-embedding-3-large
- **Re-ranking:** Cohere Rerank API
- **Evaluation:** RAGAS
- **Frontend:** Next.js 15, Tailwind CSS
- **Infra:** Docker Compose, Qdrant Cloud (free tier)

## Corpus

Cybersecurity threat intelligence reports - realistic, domain-specific, intentionally messy.

## Evaluation results

| Pipeline variant | Recall@5 | Faithfulness | p95 latency |
|---|---|---|---|
| Dense only (baseline) | - | - | - |
| + BM25 hybrid | - | - | - |
| + RRF fusion | - | - | - |
| + Reranking | - | - | - |
| Full pipeline | - | - | - |

*Populated after eval harness runs.*

## Quick start

```bash
cp .env.example .env        # add your API keys
docker-compose up -d        # starts Qdrant + Postgres
cd backend && pip install -r requirements.txt
python scripts/ingest.py    # ingest corpus
uvicorn app.main:app --reload
```

## What broke and how I fixed it

See [FAILURES.md](./FAILURES.md) - documents real issues encountered during development.

## Project structure

```
veridoc/
├── backend/
│   ├── app/
│   │   ├── api/routes/      # FastAPI route handlers
│   │   ├── core/            # config, settings, logging
│   │   ├── ingestion/       # chunking, embedding, indexing
│   │   ├── retrieval/       # hybrid search, RRF, reranking
│   │   ├── evaluation/      # RAGAS harness, ablation runner
│   │   └── observability/   # query tracing, metrics collection
│   └── tests/
├── frontend/
│   └── src/
│       ├── app/             # Next.js pages
│       └── components/
│           ├── chat/        # query interface + citations
│           ├── dashboard/   # corpus stats, ingestion view
│           └── observability/ # per-query trace viewer
├── data/
│   ├── raw/                 # source documents
│   ├── processed/           # chunked + metadata
│   └── eval/                # eval questions + ground truth
├── docker/
└── scripts/                 # ingest, eval, benchmark
```
