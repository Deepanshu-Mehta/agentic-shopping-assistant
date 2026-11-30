import logging

import cohere
import instructor
from google import genai
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Document, Fusion, FusionQuery, Prefetch

from api.agents.utils.prompt_management import prompt_metadata, prompt_template_config
from api.core.config import config
from api.llm import MissingAPIKeyError

logger = logging.getLogger(__name__)

RAG_PROMPT_FILE = "rag.yaml"  # in agents/prompts/
RAG_PROMPT_KEY = "rag"


# Structured output the LLM must return
class RAGUsedContext(BaseModel):
    id: str = Field(description="The ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")


class RAGGenerationResponse(BaseModel):
    answer: str = Field(description="The answer to the question")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")


@traceable(
    run_type="embedding",
    name="create_embeddings",
    # log the vector size, not 3072 floats, on every call
    process_outputs=lambda vector: {"embedding_dim": len(vector)},
)
def create_embeddings(data, model=config.EMBEDDING_MODEL):
    client = genai.Client(api_key=config.GEMINI_API_KEY)

    response = client.models.embed_content(
        model=model,
        contents=data,
    )
    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError("Gemini returned no embedding")
    values = response.embeddings[0].values

    # record which model / vector size was actually used in the trace
    run = get_current_run_tree()
    if run:
        run.add_metadata(
            {
                "ls_provider": "google_genai",
                "ls_model_name": model,
                "embedding_dim": len(values),
            }
        )
    return values


@traceable(
    run_type="retriever",
    name="retrieve_data",
    # the Qdrant client object is not useful in a trace
    process_inputs=lambda inputs: {k: v for k, v in inputs.items() if k != "qdrant_client"},
)
def retrieve_data(query, qdrant_client, k=5, prefetch_k=config.PREFETCH_K):
    """Hybrid search: dense (Gemini) + sparse (BM25) candidates, merged with RRF."""
    query_embedding = create_embeddings(query)
    results = qdrant_client.query_points(
        collection_name=config.QDRANT_COLLECTION,
        # 1) run both searches, each returns its own top prefetch_k candidates
        prefetch=[
            # dense: semantic match on the Gemini embedding
            Prefetch(
                query=query_embedding,
                using=config.EMBEDDING_MODEL,
                limit=max(prefetch_k, k),
            ),
            # sparse: BM25 keyword match (exact words, brands, model numbers), computed by fastembed
            Prefetch(
                query=Document(text=query, model=config.SPARSE_MODEL),
                using=config.SPARSE_VECTOR_NAME,
                limit=max(prefetch_k, k),
            ),
        ],
        # 2) merge both candidate lists with Reciprocal Rank Fusion
        query=FusionQuery(fusion=Fusion.RRF),
        limit=k,
    )

    retrieved_context_ids = []
    retrieved_context = []
    similarity_scores = []
    retrieved_context_ratings = []
    retrieved_context_prices = []
    retrieved_context_images = []

    for result in results.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retrieved_context.append(result.payload["description"])
        retrieved_context_ratings.append(result.payload["average_rating"])
        retrieved_context_prices.append(result.payload.get("price"))
        retrieved_context_images.append(result.payload.get("image"))
        # with RRF this is the fused rank score, not cosine similarity
        similarity_scores.append(result.score)

    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retrieved_context,
        "retrieved_context_ratings": retrieved_context_ratings,
        "retrieved_context_prices": retrieved_context_prices,
        "retrieved_context_images": retrieved_context_images,
        "similarity_scores": similarity_scores,
    }


@traceable(run_type="retriever", name="rerank")
def rerank(query, retrieved_context, top_n=5, model=config.RERANK_MODEL):
    """Re-order the hybrid candidates with Cohere's reranker and keep the top_n.

    Without a COHERE_API_KEY, or if Cohere fails, falls back to the hybrid order
    so the assistant still answers."""
    documents = retrieved_context["retrieved_context"]
    order = list(range(min(top_n, len(documents))))  # fallback: hybrid order
    rerank_scores = [None] * len(order)
    reranked = False

    if config.COHERE_API_KEY and documents:
        try:
            client = cohere.ClientV2(api_key=config.COHERE_API_KEY)
            response = client.rerank(model=model, query=query, documents=documents, top_n=top_n)
            # each result points back to its position in documents (index)
            order = [r.index for r in response.results]
            rerank_scores = [r.relevance_score for r in response.results]
            reranked = True
        except Exception:
            logger.warning("Cohere rerank failed, keeping hybrid order", exc_info=True)
    elif not config.COHERE_API_KEY:
        logger.warning("COHERE_API_KEY is not set, skipping rerank")

    run = get_current_run_tree()
    if run:
        run.add_metadata({"rerank_model": model, "reranked": reranked})

    # re-order every per-product list the same way
    result = {key: [values[i] for i in order] for key, values in retrieved_context.items()}
    result["rerank_scores"] = rerank_scores
    return result


@traceable(run_type="parser", name="process_context")
def process_context(context):
    formatted_context = ""
    prices = context.get("retrieved_context_prices") or [None] * len(context["retrieved_context_ids"])
    for id, chunk, rating, price in zip(
        context["retrieved_context_ids"],
        context["retrieved_context"],
        context["retrieved_context_ratings"],
        prices,
    ):
        price_text = f"${price:.2f}" if isinstance(price, (int, float)) else "unknown"
        formatted_context += f"- ID : {id}, rating: {rating}, price: {price_text}, description: {chunk} \n"
    return formatted_context


@traceable(run_type="prompt", name="build_prompt")
def build_prompt(preprocessed_context, question, yaml_file=RAG_PROMPT_FILE, prompt_key=RAG_PROMPT_KEY):
    # the prompt text lives in agents/prompts/<yaml_file> as a Jinja template
    template = prompt_template_config(yaml_file, prompt_key)
    prompt = template.render(preprocessed_context=preprocessed_context, question=question)

    # record which prompt version produced this answer
    run = get_current_run_tree()
    if run:
        metadata = prompt_metadata(yaml_file)
        run.add_metadata(
            {
                "prompt_file": yaml_file,
                "prompt_key": prompt_key,
                "prompt_name": metadata.get("name"),
                "prompt_version": metadata.get("version"),
            }
        )
    return prompt


@traceable(
    run_type="llm",
    name="generate_ans",
    metadata={"ls_provider": "google_genai", "ls_model_name": config.GENERATION_MODEL},
)
def generate_ans(prompt):
    # instructor sends the pydantic schema to Gemini and validates the reply
    client = instructor.from_genai(
        genai.Client(api_key=config.GEMINI_API_KEY),
        mode=instructor.Mode.GENAI_TOOLS,
    )
    result, raw_response = client.chat.completions.create_with_completion(
        model=config.GENERATION_MODEL,
        response_model=RAGGenerationResponse,
        messages=[{"role": "user", "content": prompt}],
    )

    # token usage shows up in LangSmith's tokens / cost columns
    usage = raw_response.usage_metadata
    run = get_current_run_tree()
    if run and usage:
        thoughts = usage.thoughts_token_count or 0
        run.set(
            usage_metadata={
                "input_tokens": usage.prompt_token_count or 0,
                "output_tokens": (usage.candidates_token_count or 0) + thoughts,
                "total_tokens": usage.total_token_count or 0,
                "output_token_details": {"reasoning": thoughts},
            }
        )
    return result


def build_references(references, retrieved_context):
    """Keep only references that were actually retrieved (drops invented IDs)
    and attach the product's rating, price and image from Qdrant."""
    products = {
        id: {"rating": rating, "price": price, "image": image}
        for id, rating, price, image in zip(
            retrieved_context["retrieved_context_ids"],
            retrieved_context["retrieved_context_ratings"],
            retrieved_context["retrieved_context_prices"],
            retrieved_context["retrieved_context_images"],
        )
    }
    used = []
    seen = set()
    for ref in references:
        # skip invented IDs and products the model listed twice
        if ref.id in products and ref.id not in seen:
            seen.add(ref.id)
            used.append({"id": ref.id, "description": ref.description, **products[ref.id]})
    return used


@traceable(run_type="chain", name="rag_pipeline")
def rag_pipeline(question, top_k=5):
    # fail fast with a clear 400 instead of a provider error (502)
    if not config.GEMINI_API_KEY:
        raise MissingAPIKeyError("GEMINI_API_KEY is not set")

    qdrant_client = QdrantClient(config.QDRANT_URL)

    # 1) hybrid search casts a wide net, 2) the reranker picks the best top_k
    candidates = retrieve_data(question, qdrant_client, max(config.RERANK_CANDIDATES, top_k))
    retrieved_context = rerank(question, candidates, top_k)

    if retrieved_context["retrieved_context_ids"]:
        prompt = build_prompt(process_context(retrieved_context), question)
        result = generate_ans(prompt)
        answer = result.answer
        references = build_references(result.references, retrieved_context)
    else:
        answer = "I couldn't find any matching products."
        references = []

    # full result (also the LangSmith trace output) so evals can score
    # retrieval and answer quality; the API exposes "answer" and "references"
    return {
        "question": question,
        "answer": answer,
        "references": references,
        **retrieved_context,
    }
