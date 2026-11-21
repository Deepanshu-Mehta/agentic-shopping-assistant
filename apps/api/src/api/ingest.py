"""Embed products from a metadata JSONL file and load them into Qdrant.

Usage (from the repo root):
    uv run --package api python -m api.ingest data/meta_Electronics_..._sample_1000.jsonl --limit 50
"""

import argparse
import json
import math
import random

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from api.agents.rag import create_embeddings
from api.core.config import config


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


def ingest(path: str, limit: int, seed: int = 20) -> int:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    products = [to_product(r) for r in rows]
    products = [p for p in products if p["description"]]
    random.Random(seed).shuffle(products)
    products = products[:limit]

    client = QdrantClient(config.QDRANT_URL)
    if not client.collection_exists(config.QDRANT_COLLECTION):
        client.create_collection(
            collection_name=config.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
        )

    vectors = [create_embeddings(p["description"]) for p in products]
    client.upsert(
        collection_name=config.QDRANT_COLLECTION,
        wait=True,
        points=[PointStruct(id=i, vector=v, payload=p) for i, (v, p) in enumerate(zip(vectors, products))],
    )
    return len(products)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    print(f"Ingested {ingest(args.path, args.limit)} products into {config.QDRANT_COLLECTION}")
