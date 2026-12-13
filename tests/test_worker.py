
import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

import worker
from models import Document, Job, DocumentChunk


# --------------------------------------------------
# Helpers
# --------------------------------------------------

async def create_test_job(session_factory, **job_fields):
    async with session_factory() as db:
        document = Document(
            text="The company is headquartered in Toronto."
        )
        db.add(document)
        await db.flush()

        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            text="The company is headquartered in Toronto.",
        )
        db.add(chunk)

        fields = {
            "document_id": document.id,
            "question": "Where is the company headquartered?",
            "status": "queued",
        }
        fields.update(job_fields)

        job = Job(**fields)
        db.add(job)

        await db.commit()
        await db.refresh(job)

        return job.id


async def get_job(session_factory, job_id):
    async with session_factory() as db:
        result = await db.execute(
            select(Job).where(Job.id == job_id)
        )
        job = result.scalar_one()

        return {
            "status": job.status,
            "answer": job.answer,
            "error": job.error,
            "attempts": job.attempts,
            "next_retry_at": job.next_retry_at,
            "processing_started_at": job.processing_started_at,
            "last_heartbeat_at": job.last_heartbeat_at,
        }


def mock_retrieval(monkeypatch):
    # Simulate embedding generation without loading the real model.
    monkeypatch.setattr(
        worker,
        "generate_document_embeddings",
        lambda texts: [[0.1] * 1024 for _ in texts],
    )

    monkeypatch.setattr(
        worker,
        "generate_query_embedding",
        lambda question: [0.1] * 1024,
    )

    # Async replacement for the real pgvector retrieval query.
    async def fake_retrieve(db, document_id, query_embedding, limit=5):
        result = await db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
            .limit(limit)
        )
        return result.scalars().all()

    monkeypatch.setattr(
        worker,
        "retrieve_relevant_chunks",
        fake_retrieve,
    )


def mock_database(monkeypatch, test_session_factory):
    monkeypatch.setattr(
        worker,
        "AsyncSessionLocal",
        test_session_factory,
    )


# --------------------------------------------------
# 1. Successful processing
# --------------------------------------------------

@pytest.mark.asyncio
async def test_process_job_success(test_session_factory, monkeypatch):
    mock_database(monkeypatch, test_session_factory)
    mock_retrieval(monkeypatch)

    job_id = await create_test_job(test_session_factory)

    async def fake_answer_question_async(document_text, question):
        assert "Toronto" in document_text
        assert "Where" in question
        return "Toronto"

    monkeypatch.setattr(
        worker,
        "answer_question_async",
        fake_answer_question_async,
    )

    result = await worker.process_one_job(worker_id=1)

    job = await get_job(test_session_factory, job_id)

    assert result is True
    assert job["status"] == "completed"
    assert job["answer"] == "Toronto"
    assert job["error"] is None
    assert job["attempts"] == 1
    assert job["processing_started_at"] is None
    assert job["last_heartbeat_at"] is None


# --------------------------------------------------
# 2. Retry after a temporary failure
# --------------------------------------------------

@pytest.mark.asyncio
async def test_process_job_retry(test_session_factory, monkeypatch):
    mock_database(monkeypatch, test_session_factory)
    mock_retrieval(monkeypatch)

    job_id = await create_test_job(test_session_factory)

    async def failing_answer_question_async(document_text, question):
        raise RuntimeError("Simulated Groq failure")

    monkeypatch.setattr(
        worker,
        "answer_question_async",
        failing_answer_question_async,
    )

    await worker.process_one_job(worker_id=1)

    job = await get_job(test_session_factory, job_id)

    assert job["status"] == "queued"
    assert job["attempts"] == 1
    assert job["error"] == "Simulated Groq failure"
    assert job["next_retry_at"] is not None
    assert job["processing_started_at"] is None
    assert job["last_heartbeat_at"] is None


# --------------------------------------------------
# 3. Failure after maximum attempts
# --------------------------------------------------

@pytest.mark.asyncio
async def test_process_job_permanent_failure(
    test_session_factory,
    monkeypatch,
):
    mock_database(monkeypatch, test_session_factory)
    mock_retrieval(monkeypatch)

    job_id = await create_test_job(
        test_session_factory,
        attempts=2,
        max_attempts=3,
    )

    async def failing_answer_question_async(document_text, question):
        raise RuntimeError("Simulated permanent failure")

    monkeypatch.setattr(
        worker,
        "answer_question_async",
        failing_answer_question_async,
    )

    await worker.process_one_job(worker_id=1)

    job = await get_job(test_session_factory, job_id)

    assert job["status"] == "failed"
    assert job["attempts"] == 3
    assert job["error"] == "Simulated permanent failure"
    assert job["next_retry_at"] is None


# --------------------------------------------------
# 4. Missing document
# --------------------------------------------------

@pytest.mark.asyncio
async def test_process_job_with_missing_document(
    test_session_factory,
    monkeypatch,
):
    mock_database(monkeypatch, test_session_factory)

    async with test_session_factory() as db:
        job = Job(
            document_id=999999,
            question="Where is the company headquartered?",
            status="queued",
        )

        db.add(job)
        await db.commit()
        await db.refresh(job)

        job_id = job.id

    result = await worker.process_one_job(worker_id=1)

    job = await get_job(test_session_factory, job_id)

    assert result is True
    assert job["status"] == "failed"
    assert job["error"] == "Associated document not found"


# --------------------------------------------------
# 5. No queued jobs
# --------------------------------------------------

@pytest.mark.asyncio
async def test_no_queued_jobs(test_session_factory, monkeypatch):
    mock_database(monkeypatch, test_session_factory)

    result = await worker.process_one_job(worker_id=1)

    assert result is False


# --------------------------------------------------
# 6. Recover a stuck job
# --------------------------------------------------

@pytest.mark.asyncio
async def test_recover_stuck_job(test_session_factory, monkeypatch):
    mock_database(monkeypatch, test_session_factory)

    old_time = datetime.now(timezone.utc) - timedelta(minutes=2)

    job_id = await create_test_job(
        test_session_factory,
        status="processing",
        attempts=1,
        processing_started_at=old_time,
        last_heartbeat_at=old_time,
    )

    await worker.recover_stuck_jobs()

    job = await get_job(test_session_factory, job_id)

    assert job["status"] == "queued"
    assert job["error"] == "Worker timed out during processing"
    assert job["next_retry_at"] is not None
    assert job["processing_started_at"] is None
    assert job["last_heartbeat_at"] is None


# --------------------------------------------------
# 7. Recover a stuck job at its attempt limit
# --------------------------------------------------

@pytest.mark.asyncio
async def test_recover_stuck_job_at_attempt_limit(
    test_session_factory,
    monkeypatch,
):
    mock_database(monkeypatch, test_session_factory)

    old_time = datetime.now(timezone.utc) - timedelta(minutes=2)

    job_id = await create_test_job(
        test_session_factory,
        status="processing",
        attempts=3,
        max_attempts=3,
        processing_started_at=old_time,
        last_heartbeat_at=old_time,
    )

    await worker.recover_stuck_jobs()

    job = await get_job(test_session_factory, job_id)

    assert job["status"] == "failed"
    assert job["error"] == "Worker timed out during processing"
    assert job["next_retry_at"] is None


# --------------------------------------------------
# 8. Heartbeat updates a processing job
# --------------------------------------------------

@pytest.mark.asyncio
async def test_heartbeat_updates_processing_job(
    test_session_factory,
    monkeypatch,
):
    mock_database(monkeypatch, test_session_factory)

    job_id = await create_test_job(
        test_session_factory,
        status="processing",
    )

    stop_event = asyncio.Event()

    original_wait_for = asyncio.wait_for
    calls = 0

    async def fast_wait_for(awaitable, timeout):
        nonlocal calls
        calls += 1

        if calls == 1:
            # Simulate the heartbeat interval expiring.
            return await original_wait_for(awaitable, timeout=0.001)

        # Stop the heartbeat after it has had one chance to update.
        stop_event.set()
        return await original_wait_for(awaitable, timeout=0.1)

    monkeypatch.setattr(worker.asyncio, "wait_for", fast_wait_for)

    await worker.heartbeat_loop(job_id, stop_event)

    job = await get_job(test_session_factory, job_id)

    assert job["last_heartbeat_at"] is not None
    assert calls == 2


# --------------------------------------------------
# 9. Worker uses stored chunks in the correct order
# --------------------------------------------------

@pytest.mark.asyncio
async def test_worker_uses_stored_chunks_in_order(
    test_session_factory,
    monkeypatch,
):
    mock_database(monkeypatch, test_session_factory)
    mock_retrieval(monkeypatch)

    async with test_session_factory() as db:
        document = Document(text="Original full document text.")
        db.add(document)
        await db.flush()

        job = Job(
            document_id=document.id,
            question="What is the document about?",
            status="queued",
        )
        db.add(job)

        # Intentionally insert chunks out of order.
        db.add_all([
            DocumentChunk(
                document_id=document.id,
                chunk_index=2,
                text="Third section.",
            ),
            DocumentChunk(
                document_id=document.id,
                chunk_index=0,
                text="First section.",
            ),
            DocumentChunk(
                document_id=document.id,
                chunk_index=1,
                text="Second section.",
            ),
        ])

        await db.commit()
        await db.refresh(job)

        job_id = job.id

    received = {}

    async def fake_answer_question_async(document_text, question):
        received["document_text"] = document_text
        received["question"] = question
        return "The document has three sections."

    monkeypatch.setattr(
        worker,
        "answer_question_async",
        fake_answer_question_async,
    )

    result = await worker.process_one_job(worker_id=1)

    assert result is True

    assert received["document_text"] == (
        "First section.\n\n"
        "Second section.\n\n"
        "Third section."
    )

    assert received["question"] == "What is the document about?"

    job = await get_job(test_session_factory, job_id)

    assert job["status"] == "completed"
    assert job["answer"] == "The document has three sections."
    assert job["attempts"] == 1
