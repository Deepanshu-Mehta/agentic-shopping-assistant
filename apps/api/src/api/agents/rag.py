import instructor
from google import genai
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from api.core.config import config
from api.llm import MissingAPIKeyError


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
def retrieve_data(query, qdrant_client, k=5):
    query_embedding = create_embeddings(query)
    results = qdrant_client.query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_embedding,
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
        similarity_scores.append(result.score)

    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retrieved_context,
        "retrieved_context_ratings": retrieved_context_ratings,
        "retrieved_context_prices": retrieved_context_prices,
        "retrieved_context_images": retrieved_context_images,
        "similarity_scores": similarity_scores,
    }


@traceable(run_type="parser", name="process_context")
def process_context(context):
    formatted_context = ""
    for id, chunk, rating in zip(
        context["retrieved_context_ids"],
        context["retrieved_context"],
        context["retrieved_context_ratings"],
    ):
        formatted_context += f"- ID : {id}, rating: {rating}, description: {chunk} \n"
    return formatted_context


@traceable(run_type="prompt", name="build_prompt")
def build_prompt(preprocessed_context, question):
    prompt = f"""
You are a shopping assistant that can answer questions about the products in stock.

You will be given a question and a list of context.

Instructions:
- You need to answer question based on the provided context only.
- Never use word context and refer to it as the available products.
- As an output you need to provide:

* The answer to the question based on the provided context only.
* The list of the IDs of the products that were used to answer the question. Only return the ones that are used in the answer.
* Short description (1-2 sentences) of the item based on the description provided in the context.

- The short description should have the name of the item.
- The answer to the question should contain detailed information about the product and be returned with detailed specification in bullet points.

Context:
{preprocessed_context}

Question:
{question}
    """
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

    retrieved_context = retrieve_data(question, qdrant_client, top_k)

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
