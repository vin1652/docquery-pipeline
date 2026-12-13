
import asyncio

from datetime import datetime, timedelta, timezone
from sqlalchemy import select, update

from database import AsyncSessionLocal
from models import Document, DocumentChunk, Job
from llm_service import answer_question_async
from embedding_service import (
    generate_document_embeddings,
    generate_query_embedding,
)


class PermanentJobError(Exception):
    """An error that should not trigger a retry."""


async def recover_stuck_jobs():
    """Requeue jobs that have been stuck in processing for over 60 seconds."""

    async with AsyncSessionLocal() as db:
        try:
            timeout = datetime.now(timezone.utc) - timedelta(seconds=60)

            result = await db.execute(
                select(Job)
                .where(
                    Job.status == "processing",
                    (
                        (Job.last_heartbeat_at < timeout)
                        | (
                            Job.last_heartbeat_at.is_(None)
                            & (Job.processing_started_at < timeout)
                        )
                    ),
                )
                .with_for_update(skip_locked=True)
            )

            stuck_jobs = result.scalars().all()

            for job in stuck_jobs:
                job.error = "Worker timed out during processing"
                job.processing_started_at = None
                job.last_heartbeat_at = None

                if job.attempts < job.max_attempts:
                    job.status = "queued"
                    job.next_retry_at = datetime.now(timezone.utc)

                    print(
                        f"Recovered stuck job {job.id}. "
                        f"Attempt {job.attempts}/{job.max_attempts}."
                    )
                else:
                    job.status = "failed"
                    job.next_retry_at = None

                    print(
                        f"Job {job.id} permanently failed after "
                        f"{job.attempts} attempts."
                    )

            await db.commit()

        except Exception:
            await db.rollback()
            raise


async def heartbeat_loop(job_id: int, stop_event: asyncio.Event):
    """Update a job's heartbeat every 20 seconds while processing."""

    while not stop_event.is_set():

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=20)
            break  # Stop event was signalled.

        except asyncio.TimeoutError:
            pass  # 20 seconds elapsed; update the heartbeat.

        async with AsyncSessionLocal() as db:
            try:
                result = await db.execute(
                    update(Job)
                    .where(
                        Job.id == job_id,
                        Job.status == "processing",
                    )
                    .values(last_heartbeat_at=datetime.now(timezone.utc))
                )

                await db.commit()

                if result.rowcount == 0:
                    break

                print(f"Heartbeat updated for job {job_id}")

            except Exception as exc:
                await db.rollback()
                print(f"Heartbeat error for job {job_id}: {exc}")


async def retrieve_relevant_chunks(
    db,
    document_id: int,
    query_embedding: list[float],
    limit: int = 5,
):
    result = await db.execute(
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.embedding.is_not(None),
        )
        .order_by(
            DocumentChunk.embedding.cosine_distance(query_embedding)
        )
        .limit(limit)
    )

    return result.scalars().all()

async def process_one_job(worker_id: int) -> bool:
    """Claim and process one queued job. Return True if a job was found."""

    # PHASE 1: Claim a job
    async with AsyncSessionLocal() as db:
        now = datetime.now(timezone.utc)

        result = await db.execute(
            select(Job)
            .where(
                Job.status == "queued",
                (Job.next_retry_at.is_(None))
                | (Job.next_retry_at <= now),
            )
            .order_by(Job.created_at, Job.id)
            .with_for_update(skip_locked=True)
            .limit(1)
        )

        job = result.scalar_one_or_none()

        if job is None:
            return False

        job_id = job.id
        document_id = job.document_id
        question = job.question

        job.status = "processing"
        job.attempts += 1
        attempts = job.attempts
        job.next_retry_at = None
        job.processing_started_at = now
        job.last_heartbeat_at = now

        await db.commit()

    print(f"Worker {worker_id}: Job {job_id} claimed.")

    # Start an independent async heartbeat task.
    stop_event = asyncio.Event()
    heartbeat_task = asyncio.create_task(
        heartbeat_loop(job_id, stop_event)
    )

    answer = None
    processing_error = None

    try:
        # PHASE 2: Load document and chunks
        async with AsyncSessionLocal() as db:
            document_result = await db.execute(
                select(Document).where(Document.id == document_id)
            )
            document = document_result.scalar_one_or_none()

            if document is None:
                raise PermanentJobError("Associated document not found")

            chunks_result = await db.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
            chunks = chunks_result.scalars().all()

            if not chunks:
                raise PermanentJobError("No chunks found for document")

            # Copy the data we need before closing the session.
            chunk_data = [
                (chunk.id, chunk.text, chunk.embedding)
                for chunk in chunks
            ]

            document_text = "\n\n".join(
                chunk_text for _, chunk_text, _ in chunk_data
            )

        # Generate embeddings for chunks that don't have them yet.
        missing_chunks = [
            (chunk_id, chunk_text)
            for chunk_id, chunk_text, embedding in chunk_data
            if embedding is None
        ]

        if missing_chunks:
            print(
                f"Job {job_id}: Generating embeddings "
                f"for {len(missing_chunks)} chunks."
            )

            missing_texts = [
                chunk_text for _, chunk_text in missing_chunks
            ]

            # CPU-heavy inference runs outside the event loop.
            new_embeddings = await asyncio.to_thread(
                generate_document_embeddings,
                missing_texts,
            )

            if len(new_embeddings) != len(missing_chunks):
                raise RuntimeError("Embedding count mismatch")

            # Save the generated embeddings.
            async with AsyncSessionLocal() as db:
                for (chunk_id, _), embedding in zip(
                    missing_chunks, new_embeddings
                ):
                    await db.execute(
                        update(DocumentChunk)
                        .where(DocumentChunk.id == chunk_id)
                        .values(embedding=embedding)
                    )

                await db.commit()

        # PHASE 3: Embed question, retrieve context, call Groq.
        query_embedding = await asyncio.to_thread(
            generate_query_embedding,
            question,
        )

        async with AsyncSessionLocal() as db:
            relevant_chunks = await retrieve_relevant_chunks(
                db,
                document_id,
                query_embedding,
                limit=5,
            )

            if not relevant_chunks:
                raise PermanentJobError(
                    "No relevant embedded chunks found"
                )

            context = "\n\n".join(
                chunk.text for chunk in relevant_chunks
            )

        print(f"Job {job_id}: Retrieved relevant chunks.")

        # This is network I/O, so use the async Groq function.
        answer = await answer_question_async(context, question)

        print(f"Job {job_id}: Answer generated.")

    except PermanentJobError as exc:
        processing_error = exc

    except Exception as exc:
        processing_error = exc
        print(f"Job {job_id}: Processing error: {exc}")

    finally:
        # Stop the heartbeat and wait for it to finish.
        stop_event.set()
        await heartbeat_task

    # PHASE 4: Persist the final job status.
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Job).where(Job.id == job_id)
        )
        job = result.scalar_one()

        now = datetime.now(timezone.utc)

        if processing_error is None:
            job.status = "completed"
            job.answer = answer
            job.error = None
            job.next_retry_at = None

            print(f"Job {job_id}: Completed successfully.")

        elif isinstance(processing_error, PermanentJobError):
            job.status = "failed"
            job.error = str(processing_error)[:2000]
            job.next_retry_at = None

            print(f"Job {job_id}: Permanently failed.")

        else:
            job.error = str(processing_error)[:2000]

            if attempts < job.max_attempts:
                retry_delay = 2 ** attempts
                job.status = "queued"
                job.next_retry_at = now + timedelta(
                    seconds=retry_delay
                )

                print(
                    f"Job {job_id}: Retry scheduled in "
                    f"{retry_delay} seconds."
                )
            else:
                job.status = "failed"
                job.next_retry_at = None

                print(f"Job {job_id}: Maximum attempts reached.")

        job.processing_started_at = None
        job.last_heartbeat_at = None

        await db.commit()

    return True


async def worker_loop(worker_id: int):
    print(f"Worker {worker_id} started.")

    while True:
        try:
            job_found = await process_one_job(worker_id)

            if not job_found:
                await asyncio.sleep(2)

        except Exception as exc:
            print(f"Worker {worker_id}: Error: {exc}")
            await asyncio.sleep(2)


async def recovery_loop():
    print("Recovery loop started.")

    while True:
        try:
            await recover_stuck_jobs()
        except Exception as exc:
            print(f"Recovery loop error: {exc}")

        await asyncio.sleep(10)


async def main():
    tasks = [
        asyncio.create_task(worker_loop(1)),
        asyncio.create_task(worker_loop(2)),
        asyncio.create_task(recovery_loop()),
    ]

    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())


