# DocQuery Pipeline

An asynchronous, database-backed Retrieval-Augmented Generation (RAG) pipeline built from scratch using Python, FastAPI, PostgreSQL, and Docker.

DocQuery allows users to upload documents and ask multiple questions about the same document. Document processing and question answering happen asynchronously through background workers, while job status and results are persisted in PostgreSQL.

## Overview

Traditional API endpoints often keep a request open while performing computationally expensive operations such as generating embeddings or calling an LLM.

This project takes a different approach:

1. Documents are uploaded and split into smaller chunks.
2. Questions are submitted against an existing document.
3. Each question creates a background processing job.
4. Workers asynchronously process queued jobs.
5. Relevant document chunks are retrieved using vector similarity search.
6. An LLM generates an answer using the retrieved context.
7. The result and job status are saved to PostgreSQL.

The API returns a job ID immediately, allowing clients to retrieve the result independently of the processing time.

## Architecture

```text
                 Client
                   |
                   v
              FastAPI API
                   |
          +--------+--------+
          |                 |
          v                 v
    POST /documents    POST /documents/{id}/jobs
          |                 |
          v                 v
    Store Document       Create Job
          |                 |
          v                 v
    Split into Chunks    PostgreSQL
          |                 |
          v                 v
      PostgreSQL       Background Workers
                            |
                            v
                   Check Existing Embeddings
                            |
                            v
                   Generate Missing Embeddings
                            |
                            v
                   Embed User Question
                            |
                            v
                   Vector Similarity Search
                            |
                            v
                     Retrieve Context
                            |
                            v
                       Groq LLM
                            |
                            v
                   Save Answer and Status
                            |
                            v
                   GET /jobs/{job_id}
```

## Key Features

- **Asynchronous API:** FastAPI endpoints use async database operations.
- **Background processing:** Independent workers process queued jobs without blocking API requests.
- **Job management:** Jobs have persisted statuses, processing attempts, and error information.
- **Retry handling:** Failed jobs can be retried with exponential backoff.
- **Stuck-job recovery:** Heartbeats and recovery logic help identify and recover abandoned jobs.
- **Concurrent workers:** Multiple asyncio workers can process independent jobs.
- **Document chunking:** Documents are split into smaller chunks for retrieval.
- **Vector embeddings:** Qwen3 Embedding generates document and query embeddings.
- **Embedding reuse:** Existing document chunk embeddings are reused across multiple questions about the same document.
- **Semantic retrieval:** pgvector performs cosine-distance similarity search.
- **LLM integration:** Groq generates answers using retrieved document context.
- **Dockerized environment:** Docker Compose runs PostgreSQL, database migrations, the API, and workers.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10 |
| API | FastAPI |
| Database | PostgreSQL 18 |
| ORM | SQLAlchemy 2.x |
| Database driver | asyncpg |
| Migrations | Alembic |
| Vector search | pgvector |
| Embedding model | Qwen/Qwen3-Embedding-0.6B |
| LLM | Groq API |
| Async processing | asyncio |
| CPU offloading | asyncio.to_thread |
| Testing | pytest, pytest-asyncio |
| HTTP testing | HTTPX |
| Containerization | Docker, Docker Compose |

## Project Structure

```text
docquery-pipeline/
│
├── main.py                 # FastAPI endpoints
├── schemas.py              # Pydantic request/response schemas
├── database.py
