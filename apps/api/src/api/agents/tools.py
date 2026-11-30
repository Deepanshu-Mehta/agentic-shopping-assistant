"""Tools the agent can call (see notebooks/week3/04-Agent-SingleTurn.ipynb).

The name, type hints and docstring of each tool are what the LLM sees
(via get_tool_description), so keep them accurate.
"""

import re

from langsmith import traceable
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny

from api.agents.rag import process_context, rerank, retrieve_data
from api.core.config import config

TOP_K = 5
MAX_TOP_K = 20

# process_context writes one line per product: "- ID : <parent_asin>, rating: ..., description: ..."
_CONTEXT_ID = re.compile(r"^- ID : (\S+),", re.MULTILINE)


def get_formatted_item_context(query: str, top_k: int = TOP_K) -> str:
    """Get the top k context, each representing an inventory item for the given query.

    Args:
        query: The query to get the top k context for
        top_k: The number of context chunks to retrieve, works best with 5 or more

    Returns:
        A string of the top k context chunks with IDs and average ratings prepending each chunk, each representing an inventory item for a given query.
    """
    # the LLM picks top_k; keep it in the same range as the /rag/chat API (1-20)
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    qdrant_client = QdrantClient(config.QDRANT_URL)

    # same retrieval as the RAG pipeline: hybrid search for candidates, then rerank to top_k
    candidates = retrieve_data(query, qdrant_client, max(config.RERANK_CANDIDATES, top_k))
    context = rerank(query, candidates, top_k)

    return process_context(context)


TOOLS = [get_formatted_item_context]


def context_ids(tool_output: str) -> list[str]:
    """Product IDs in a get_formatted_item_context result."""
    return _CONTEXT_ID.findall(tool_output)


@traceable(
    run_type="retriever",
    name="get_products",
    process_inputs=lambda inputs: {k: v for k, v in inputs.items() if k != "qdrant_client"},
)
def get_products(ids: list[str], qdrant_client: QdrantClient | None = None) -> dict:
    """Look up products by ID (parent_asin) for the product cards.

    Returns the same per-product lists as retrieve_data, so build_references can use it.
    """
    products = {
        "retrieved_context_ids": [],
        "retrieved_context_ratings": [],
        "retrieved_context_prices": [],
        "retrieved_context_images": [],
    }
    if not ids:
        return products

    qdrant_client = qdrant_client or QdrantClient(config.QDRANT_URL)
    points, _ = qdrant_client.scroll(
        collection_name=config.QDRANT_COLLECTION,
        # parent_asin has a keyword index in the collection
        scroll_filter=Filter(must=[FieldCondition(key="parent_asin", match=MatchAny(any=list(ids)))]),
        limit=len(ids),
        with_payload=True,
        with_vectors=False,
    )
    for point in points:
        payload = point.payload or {}
        products["retrieved_context_ids"].append(payload.get("parent_asin"))
        products["retrieved_context_ratings"].append(payload.get("average_rating"))
        products["retrieved_context_prices"].append(payload.get("price"))
        products["retrieved_context_images"].append(payload.get("image"))
    return products
