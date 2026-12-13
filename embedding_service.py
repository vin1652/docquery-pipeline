
from functools import lru_cache

from sentence_transformers import SentenceTransformer


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Load Qwen once and reuse it throughout the worker's lifetime.
    """
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )

    print("Embedding model loaded successfully!")

    return model


def generate_document_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate normalized embeddings for document chunks.
    """
    if not texts:
        return []

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embeddings.tolist()


def generate_query_embedding(query: str) -> list[float]:
    """
    Generate an embedding for a user's question.
    """
    model = get_embedding_model()

    embedding = model.encode(
        [query],
        prompt_name="query",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embedding[0].tolist()
