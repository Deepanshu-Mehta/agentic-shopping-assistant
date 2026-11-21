from google import genai
from qdrant_client import QdrantClient

from api.core.config import config


def create_embeddings(data, model=config.EMBEDDING_MODEL):
    client = genai.Client(api_key=config.GEMINI_API_KEY)

    response = client.models.embed_content(
        model=model,
        contents=data,
    )
    return response.embeddings[0].values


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

    for result in results.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retrieved_context.append(result.payload["description"])
        retrieved_context_ratings.append(result.payload["average_rating"])
        similarity_scores.append(result.score)

    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retrieved_context,
        "retrieved_context_ratings": retrieved_context_ratings,
        "similarity_scores": similarity_scores,
    }


def process_context(context):
    formatted_context = ""
    for id, chunk, rating in zip(
        context["retrieved_context_ids"],
        context["retrieved_context"],
        context["retrieved_context_ratings"],
    ):
        formatted_context += f"- ID : {id}, rating: {rating}, description: {chunk} \n"
    return formatted_context


def build_prompt(preprocessed_context, question):
    prompt = f"""
You are a shopping assistant that can answer questions about the products in stock.

You will be given a question and a list of context.

Instructions:
    - You need to answer question based on the provided context only.
    - Never use word context and refer to it as the available products.

Context:
{preprocessed_context}

Question:
{question}
    """
    return prompt


def generate_ans(prompt):
    client = genai.Client(api_key=config.GEMINI_API_KEY)
    response = client.models.generate_content(
        model=config.GENERATION_MODEL,
        contents=prompt,
    )
    return response.text or ""


def rag_pipeline(question, top_k=5):
    qdrant_client = QdrantClient(config.QDRANT_URL)

    retrieved_context = retrieve_data(question, qdrant_client, top_k)
    if not retrieved_context["retrieved_context_ids"]:
        return "I couldn't find any matching products."

    prompt = build_prompt(process_context(retrieved_context), question)
    response = generate_ans(prompt)

    return response
