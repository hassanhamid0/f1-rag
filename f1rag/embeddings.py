"""Turn text into embedding vectors with a small open-source model that runs locally on CPU.

Model: BAAI/bge-small-en-v1.5 (384 dimensions, ~130 MB, strong retrieval quality for its size).

BGE models are trained with an instruction prefix on the *query* side only. Documents are
embedded as-is; questions get the prefix below. Skipping it noticeably hurts retrieval.
"""

from functools import lru_cache

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)  # load the model once per process, not on every call
def _model():
    # Imported here, not at the top: sentence-transformers pulls in PyTorch (slow to import),
    # and code that never embeds anything (tests, the SQL path) shouldn't pay for it.
    from sentence_transformers import SentenceTransformer

    # Use the copy already on disk first: otherwise every start makes a network check with the
    # Hugging Face Hub, which once stalled for 2 minutes on a slow connection. Download only
    # if the model has never been fetched.
    try:
        return SentenceTransformer(MODEL_NAME, local_files_only=True)
    except OSError:
        return SentenceTransformer(MODEL_NAME)


def embed_documents(texts: list[str]) -> np.ndarray:
    # normalize_embeddings=True scales every vector to length 1, so cosine similarity
    # becomes a simple dot product (and matches the vector_cosine_ops index).
    # NumPy arrays (not Python lists) so pgvector's psycopg adapter sends them as VECTOR.
    return _model().encode(texts, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=len(texts) > 100)


def embed_query(question: str) -> np.ndarray:
    return _model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
