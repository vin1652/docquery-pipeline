
import pytest
from chunking import chunk_text
from models import Document, DocumentChunk, Job
from sqlalchemy import select


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_returns_one_chunk():
    result = chunk_text("This is a short document.")

    assert len(result) == 1
    assert result[0] == "This is a short document."


def test_long_text_is_split_into_chunks():
    text = " ".join(f"word{i}" for i in range(450))

    result = chunk_text(text, chunk_size=200, overlap=40)

    assert len(result) == 3
    assert [len(chunk.split()) for chunk in result] == [200, 200, 130]


def test_chunks_have_expected_overlap():
    text = " ".join(f"word{i}" for i in range(450))

    result = chunk_text(text, chunk_size=200, overlap=40)

    first_chunk_words = result[0].split()
    second_chunk_words = result[1].split()

    assert first_chunk_words[-40:] == second_chunk_words[:40]


def test_invalid_chunk_size_raises_error():
    with pytest.raises(ValueError):
        chunk_text("Some text", chunk_size=0)


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        chunk_text("Some text", chunk_size=100, overlap=100)




@pytest.mark.asyncio
async def test_create_document_stores_chunks(client, test_session_factory):
    document_text = " ".join(f"word{i}" for i in range(450))

    response = await client.post(
        "/documents",
        json={
            "document_text": document_text,
        },
    )

    assert response.status_code == 201

    document_id = response.json()["id"]

    async with test_session_factory() as db:
        document_result = await db.execute(
            select(Document).where(Document.id == document_id)
        )
        document = document_result.scalar_one_or_none()

        chunks_result = await db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
        chunks = chunks_result.scalars().all()

        assert document is not None
        assert document.text == document_text

        assert len(chunks) == 3
        assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]

        expected_chunks = chunk_text(document_text)

        assert [chunk.text for chunk in chunks] == expected_chunks



