
from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from chunking import chunk_text
from models import Document, DocumentChunk, Job
from schemas import (
    DocumentCreate,
    DocumentResponse,
    JobCreate,
    JobResponse,
)

app = FastAPI(title="DocQuery Pipeline")


@app.get("/health")
async def health_check():
    return {"status": "ok"}


# 1. Create a document and store its chunks.
@app.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_document(
    request: DocumentCreate,
    db: AsyncSession = Depends(get_db),
):
    try:
        # Save the original document.
        document = Document(text=request.document_text)
        db.add(document)

        # Generate the document ID.
        await db.flush()

        # Split the document into chunks.
        chunks = chunk_text(request.document_text)

        # Save the chunks.
        for index, chunk in enumerate(chunks):
            document_chunk = DocumentChunk(
                document_id=document.id,
                chunk_index=index,
                text=chunk,
            )
            db.add(document_chunk)

        await db.commit()
        await db.refresh(document)

        return document

    except Exception:
        await db.rollback()
        raise


# 2. Create a job for an existing document.
@app.post(
    "/documents/{document_id}/jobs",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_job(
    document_id: int,
    request: JobCreate,
    db: AsyncSession = Depends(get_db),
):
    try:
        # Verify that the document exists.
        result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()

        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found",
            )

        # Create a new job linked to the existing document.
        job = Job(
            document_id=document_id,
            question=request.question,
            status="queued",
        )
        db.add(job)

        await db.commit()
        await db.refresh(job)

        return job

    except Exception:
        await db.rollback()
        raise


# 3. Retrieve a job's status and answer.
@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: int,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Job).where(Job.id == job_id)
    )

    job = result.scalar_one_or_none()

    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )

    return job
