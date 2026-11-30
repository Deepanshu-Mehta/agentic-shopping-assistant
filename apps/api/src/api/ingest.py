"""Embed products from a metadata JSONL file and load them into the hybrid Qdrant collection.

Each product gets two vectors (same layout as notebooks/week2/03-Hybrid-Search.ipynb):
  - dense  "gemini-embedding-001": Gemini embedding of the description (meaning)
  - sparse "bm25":                 BM25 keyword weights, computed locally by fastembed

Point IDs are the 1-based line numbers in the file, so re-running updates the
same points instead of adding duplicates.

Usage (from the repo root, Qdrant running):
    uv run --package api python -m api.ingest data/meta_Electronics_..._sample_1000.jsonl
    uv run --package api python -m api.ingest data/meta_Electronics_..._sample_1000.jsonl --limit 50
"""

import argparse
import json
import math

from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from api.core.config import config

EMBED_BATCH = 100  # texts per Gemini request
UPSERT_BATCH = 100  # points per Qdrant request (3072 floats each)


def _clean(value):
    """NaN is not valid JSON, so store missing numbers as None."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def to_product(row: dict) -> dict:
    images = row.get("images") or []
    return {
        "parent_asin": row["parent_asin"],
        "description": f"{row.get('title') or ''} {' '.join(row.get('features') or [])}".strip(),
        "image": images[0].get("large", "") if images else "",
        "rating_number": _clean(row.get("rating_number")),
        "price": _clean(row.get("price")),
        "average_rating": _clean(row.get("average_rating")),
    }


def get_embeddings_batch(texts: list[str], batch_size: int = EMBED_BATCH) -> list[list[float]]:
    client = genai.Client(api_key=config.GEMINI_API_KEY)
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch: list = texts[start : start + batch_size]
        response = client.models.embed_content(model=config.EMBEDDING_MODEL, contents=batch)
        vectors = [e.values for e in response.embeddings or []]
        # a missing vector would shift every following product onto the wrong embedding
        if len(vectors) != len(batch) or not all(vectors):
            raise RuntimeError(f"Gemini returned {len(vectors)} embeddings for {len(batch)} texts")
        embeddings.extend(v for v in vectors if v)
        print(f"Embedded {len(embeddings)}/{len(texts)}")
    return embeddings


def create_collection(client: QdrantClient) -> None:
    if client.collection_exists(config.QDRANT_COLLECTION):
        return
    client.create_collection(
        collection_name=config.QDRANT_COLLECTION,
        vectors_config={
            config.EMBEDDING_MODEL: VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE)
        },
        # IDF is computed by Qdrant across the collection
        sparse_vectors_config={config.SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)},
    )
    client.create_payload_index(
        collection_name=config.QDRANT_COLLECTION,
        field_name="parent_asin",
        field_schema=PayloadSchemaType.KEYWORD,
    )


def ingest(path: str, limit: int | None = None) -> int:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    # (point id, product), id = 1-based line number
    products = [(i, to_product(r)) for i, r in enumerate(rows, start=1)]
    products = [(i, p) for i, p in products if p["description"]]
    if limit:
        products = products[:limit]

    client = QdrantClient(config.QDRANT_URL)
    create_collection(client)

    embeddings = get_embeddings_batch([p["description"] for _, p in products])
    points = [
        PointStruct(
            id=i,
            vector={
                config.EMBEDDING_MODEL: embedding,
                config.SPARSE_VECTOR_NAME: Document(text=p["description"], model=config.SPARSE_MODEL),
            },
            payload=p,
        )
        for (i, p), embedding in zip(products, embeddings)
    ]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(
            collection_name=config.QDRANT_COLLECTION,
            points=points[start : start + UPSERT_BATCH],
            wait=True,
        )
        print(f"Upserted {min(start + UPSERT_BATCH, len(points))}/{len(points)}")
    return len(points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path")
    parser.add_argument("--limit", type=int, default=None, help="only load the first N products (default: all)")
    args = parser.parse_args()
    print(f"Ingested {ingest(args.path, args.limit)} products into {config.QDRANT_COLLECTION}")
