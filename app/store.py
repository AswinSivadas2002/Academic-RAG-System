"""Save chunks in Qdrant and search them.

Each chunk is stored with two vectors:
- dense:  captures meaning ("car" matches "vehicle")
- sparse: captures exact keywords ("BM25" matches "BM25")
A search uses both and merges the two result lists.
"""

import uuid
from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from app.config import settings

COLLECTION = "chunks"
DENSE_SIZE = 384


# lru_cache means each of these is created once, on first use, then reused.
@lru_cache
def get_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


@lru_cache
def dense_model() -> TextEmbedding:
    return TextEmbedding("BAAI/bge-small-en-v1.5")


@lru_cache
def sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding("Qdrant/bm25")


def _create_collection_if_missing() -> None:
    client = get_client()
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(
        COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_SIZE, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    for field in ("course", "filename"):
        client.create_payload_index(
            COLLECTION, field, models.PayloadSchemaType.KEYWORD
        )


def _match(**fields: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in fields.items()
        ]
    )


def save_document(chunks: list[dict]) -> None:
    """Save one document's chunks, replacing any older version of it.

    A document is identified by course + filename.
    """
    course, filename = chunks[0]["course"], chunks[0]["filename"]
    texts = [chunk["text"] for chunk in chunks]
    dense = list(dense_model().embed(texts))
    sparse = list(sparse_model().embed(texts))

    _create_collection_if_missing()
    client = get_client()
    client.delete(
        COLLECTION,
        points_selector=models.FilterSelector(
            filter=_match(course=course, filename=filename)
        ),
        wait=True,
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    "dense": d.tolist(),
                    "sparse": models.SparseVector(**s.as_object()),
                },
                payload=dict(chunk),
            )
            for chunk, d, s in zip(chunks, dense, sparse, strict=True)
        ],
        wait=True,
    )


def search(question: str, course: str | None = None, limit: int = 5) -> list[dict]:
    """Return the best chunks: dicts with text, course, filename and page."""
    client = get_client()
    if not client.collection_exists(COLLECTION):
        return []  # nothing uploaded yet

    dense = next(iter(dense_model().query_embed(question)))
    sparse = next(iter(sparse_model().query_embed(question)))
    only_course = _match(course=course) if course else None
    result = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(
                query=dense.tolist(), using="dense", filter=only_course, limit=20
            ),
            models.Prefetch(
                query=models.SparseVector(**sparse.as_object()),
                using="sparse",
                filter=only_course,
                limit=20,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
    )
    return [point.payload for point in result.points]
