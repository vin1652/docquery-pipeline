
import pytest
from sqlalchemy import select, func

from models import Document, DocumentChunk, Job


@pytest.mark.asyncio
async def test_health_check(client):
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_create_document(client, test_session_factory):
    response = await client.post(
        "/documents",
        json={
            "document_text": "The company is headquartered in Toronto."
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["text"] == "The company is headquartered in Toronto."

    async with test_session_factory() as db:
        document_result = await db.execute(
            select(Document).where(Document.id == data["id"])
        )
        document = document_result.scalar_one_or_none()

        chunk_result = await db.execute(
            select(DocumentChunk).where(
                DocumentChunk.document_id == data["id"]
            )
        )
        chunks = chunk_result.scalars().all()

        assert document is not None
        assert document.text == "The company is headquartered in Toronto."
        assert len(chunks) > 0


@pytest.mark.parametrize(
    "payload",
    [
        {"document_text": ""},
        {"document_text": "x" * 20001},
        {},
    ],
)
@pytest.mark.asyncio
async def test_create_document_rejects_invalid_input(client, payload):
    response = await client.post("/documents", json=payload)

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_create_job(client, test_session_factory):
    # First, create a document.
    document_response = await client.post(
        "/documents",
        json={
            "document_text": "The company is headquartered in Toronto."
        },
    )

    assert document_response.status_code == 201

    document_id = document_response.json()["id"]

    # Then, create a job using the existing document.
    response = await client.post(
        f"/documents/{document_id}/jobs",
        json={
            "question": "Where is the company headquartered?"
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["id"] is not None
    assert data["document_id"] == document_id
    assert data["question"] == "Where is the company headquartered?"
    assert data["status"] == "queued"
    assert data["answer"] is None
    assert data["error"] is None

    async with test_session_factory() as db:
        job_result = await db.execute(
            select(Job).where(Job.id == data["id"])
        )
        job = job_result.scalar_one_or_none()

        assert job is not None
        assert job.document_id == document_id
        assert job.status == "queued"


@pytest.mark.asyncio
async def test_multiple_jobs_reuse_same_document(client, test_session_factory):
    # Create one document.
    document_response = await client.post(
        "/documents",
        json={
            "document_text": "The company is headquartered in Toronto."
        },
    )

    assert document_response.status_code == 201

    document_id = document_response.json()["id"]

    # Ask the first question.
    first_job_response = await client.post(
        f"/documents/{document_id}/jobs",
        json={
            "question": "Where is the company headquartered?"
        },
    )

    # Ask a second question about the same document.
    second_job_response = await client.post(
        f"/documents/{document_id}/jobs",
        json={
            "question": "What city is mentioned in the document?"
        },
    )

    assert first_job_response.status_code == 201
    assert second_job_response.status_code == 201

    first_job = first_job_response.json()
    second_job = second_job_response.json()

    # Both jobs must reference the same document.
    assert first_job["document_id"] == document_id
    assert second_job["document_id"] == document_id

    # They must be separate jobs.
    assert first_job["id"] != second_job["id"]

    async with test_session_factory() as db:
        document_count = await db.scalar(
            select(func.count())
            .select_from(Document)
        )

        job_count = await db.scalar(
            select(func.count())
            .select_from(Job)
        )

        assert document_count == 1
        assert job_count == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * 1001},
        {},
    ],
)
@pytest.mark.asyncio
async def test_create_job_rejects_invalid_input(client, payload):
    response = await client.post(
        "/documents/1/jobs",
        json=payload,
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_create_job_with_nonexistent_document(client):
    response = await client.post(
        "/documents/999999/jobs",
        json={
            "question": "What is this document about?"
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found"


@pytest.mark.asyncio
async def test_get_existing_job(client):
    # Create document.
    document_response = await client.post(
        "/documents",
        json={
            "document_text": "The company is headquartered in Toronto."
        },
    )

    document_id = document_response.json()["id"]

    # Create job.
    create_response = await client.post(
        f"/documents/{document_id}/jobs",
        json={
            "question": "Where is the company headquartered?"
        },
    )

    assert create_response.status_code == 201

    job_id = create_response.json()["id"]

    # Retrieve job.
    response = await client.get(f"/jobs/{job_id}")

    assert response.status_code == 200
    assert response.json()["id"] == job_id
    assert response.json()["document_id"] == document_id
    assert response.json()["status"] == "queued"


@pytest.mark.asyncio
async def test_get_nonexistent_job(client):
    response = await client.get("/jobs/999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Job not found"
