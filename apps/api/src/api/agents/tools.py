"""Tools the agent can call (see notebooks/week3/04-Agent-SingleTurn.ipynb and
notebooks/week4/02-MultipleTools.ipynb).

The name, type hints and docstring of each tool are what the LLM sees
(via get_tool_description), so keep them accurate.
"""

import logging
import re

from langsmith import traceable
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import FieldCondition, Filter, MatchAny

from api.agents.rag import create_embeddings, process_context, rerank, retrieve_data
from api.core.config import config

logger = logging.getLogger(__name__)

TOP_K = 5
MAX_TOP_K = 20
REVIEWS_TOP_K = 10  # reviews are spread over several items, so more than TOP_K by default
MAX_REVIEW_CHARS = 1000  # a few reviews run to thousands of words: keep the tool result readable

# product and review lines both start with the item's ID: "- ID : <parent_asin>, ..."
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


def get_formatted_reviews_context(query: str, item_list: list[str], top_k: int = REVIEWS_TOP_K) -> str:
    """Get the top k customer reviews matching the query, searched only among the reviews of the given items.

    Args:
        query: What to look for in the reviews, e.g. "battery life" or "complaints about the fit"
        item_list: The IDs of the items whose reviews to search, taken from earlier tool results
        top_k: The number of reviews to retrieve across all the items, works best with 10 or more for several items

    Returns:
        A string of the top k reviews, each with the ID of the item it is about and the reviewer's star rating.
    """
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    item_ids = list(dict.fromkeys(id.strip() for id in item_list if id and id.strip()))
    if not item_ids:
        return "No item IDs given: find the items first, then pass their IDs in item_list."

    try:
        reviews = retrieve_reviews(query, item_ids, top_k)
    except UnexpectedResponse as e:
        if e.status_code != 404:
            raise
        # the reviews collection is built by notebooks/week4/02-MultipleTools.ipynb
        logger.warning("Reviews collection %s not found", config.QDRANT_REVIEWS_COLLECTION)
        return "Customer reviews are not available right now."

    if not reviews:
        return "No reviews found for these items."
    return format_reviews(reviews)


@traceable(run_type="retriever", name="retrieve_reviews")
def retrieve_reviews(query: str, item_ids: list[str], top_k: int) -> list[dict]:
    """Dense search over the reviews collection, filtered to the given items (parent_asin)."""
    qdrant_client = QdrantClient(config.QDRANT_URL)
    results = qdrant_client.query_points(
        collection_name=config.QDRANT_REVIEWS_COLLECTION,
        query=create_embeddings(query),
        # only reviews of these items; parent_asin has a keyword index in the collection
        query_filter=Filter(must=[FieldCondition(key="parent_asin", match=MatchAny(any=item_ids))]),
        limit=top_k,
    )
    return [point.payload or {} for point in results.points]


def format_reviews(reviews: list[dict]) -> str:
    """One line per review, starting like a product line ("- ID : <parent_asin>,") so context_ids
    finds the items the reviews are about."""
    lines = []
    for review in reviews:
        # a single line: a review can't start a fake "- ID :" line of its own
        text = " ".join(str(review.get("text", "")).split())
        if len(text) > MAX_REVIEW_CHARS:
            text = text[:MAX_REVIEW_CHARS].rstrip() + "…"
        rating = review.get("rating")
        rating_text = f"{rating}/5" if rating is not None else "unknown"
        lines.append(f"- ID : {review.get('parent_asin')}, review rating: {rating_text}, review: {text} \n")
    return "".join(lines)


TOOLS = [get_formatted_item_context, get_formatted_reviews_context]


def context_ids(tool_output: str) -> list[str]:
    """Item IDs in a get_formatted_item_context or get_formatted_reviews_context result."""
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
