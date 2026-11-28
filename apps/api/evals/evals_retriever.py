"""Evaluate the RAG pipeline (api.agents.rag.rag_pipeline) on the LangSmith dataset.

Same metrics as notebooks/week1-RAG/05-RAG_Evals.ipynb, judged by an OpenAI model
(the pipeline itself answers with Gemini, so the judge is a different model):

- faithfulness        is the answer supported by the retrieved products?      (ragas, LLM)
- response_relevancy  does the answer address the question?                    (ragas, LLM + embeddings)
- context_precision   share of retrieved product IDs that are expected ones    (ragas, ID-based)
- context_recall      share of expected product IDs that were retrieved        (ragas, ID-based)

Usage (from the repo root, Qdrant running, keys in .env):
    uv run --package api python apps/api/evals/evals_retriever.py
    uv run --package api python apps/api/evals/evals_retriever.py --limit 5 --no-upload
"""

# warnings are silenced before ragas is imported, on purpose
# ruff: noqa: E402
import argparse
import asyncio
import math
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from api.agents.rag import RAG_PROMPT_FILE, rag_pipeline
from api.agents.utils.prompt_management import prompt_metadata
from api.core.config import config
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import Client
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    IDBasedContextPrecision,
    IDBasedContextRecall,
    ResponseRelevancy,
)

DATASET_NAME = "rag_evaluation_dataset"
JUDGE_MODEL = "gpt-4.1-mini"
JUDGE_EMBEDDING_MODEL = "text-embedding-3-small"

ragas_llm = LangchainLLMWrapper(ChatOpenAI(model=JUDGE_MODEL, temperature=0))
ragas_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=JUDGE_EMBEDDING_MODEL))


def to_score(value):
    """ragas returns numpy floats (or nan); LangSmith needs a plain number or None."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


# LangSmith calls evaluators with plain dicts:
#   outputs           -> what rag_pipeline returned
#   reference_outputs -> ground_truth, reference_context_id, reference_description


async def faithfulness(outputs: dict, reference_outputs: dict) -> dict:
    sample = SingleTurnSample(
        user_input=outputs["question"],
        response=outputs["answer"],
        retrieved_contexts=outputs["retrieved_context"],
    )
    score = await Faithfulness(llm=ragas_llm).single_turn_ascore(sample)
    return {"key": "faithfulness", "score": to_score(score)}


async def response_relevancy(outputs: dict, reference_outputs: dict) -> dict:
    sample = SingleTurnSample(
        user_input=outputs["question"],
        response=outputs["answer"],
        retrieved_contexts=outputs["retrieved_context"],
    )
    scorer = ResponseRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)
    return {"key": "response_relevancy", "score": to_score(await scorer.single_turn_ascore(sample))}


async def context_precision(outputs: dict, reference_outputs: dict) -> dict:
    # unanswerable questions have no expected products, so ID metrics don't apply
    if not reference_outputs["reference_context_id"]:
        return {"key": "context_precision", "score": None}
    sample = SingleTurnSample(
        retrieved_context_ids=outputs["retrieved_context_ids"],
        reference_context_ids=reference_outputs["reference_context_id"],
    )
    score = await IDBasedContextPrecision().single_turn_ascore(sample)
    return {"key": "context_precision", "score": to_score(score)}


async def context_recall(outputs: dict, reference_outputs: dict) -> dict:
    if not reference_outputs["reference_context_id"]:
        return {"key": "context_recall", "score": None}
    sample = SingleTurnSample(
        retrieved_context_ids=outputs["retrieved_context_ids"],
        reference_context_ids=reference_outputs["reference_context_id"],
    )
    score = await IDBasedContextRecall().single_turn_ascore(sample)
    return {"key": "context_recall", "score": to_score(score)}


EVALUATORS = [faithfulness, response_relevancy, context_precision, context_recall]


async def run(args: argparse.Namespace):
    client = Client()

    async def target(inputs: dict) -> dict:
        # rag_pipeline is synchronous; a thread lets several examples run concurrently
        return await asyncio.to_thread(rag_pipeline, inputs["question"], args.top_k)

    data = args.dataset
    if args.limit:
        dataset = client.read_dataset(dataset_name=args.dataset)
        data = list(client.list_examples(dataset_id=dataset.id, limit=args.limit))

    results = await client.aevaluate(
        target,
        data=data,
        evaluators=EVALUATORS,  # type: ignore[arg-type]  # plain async functions are accepted at runtime
        experiment_prefix=args.experiment_prefix,
        max_concurrency=args.max_concurrency,
        upload_results=not args.no_upload,
        metadata={
            "top_k": args.top_k,
            "collection": config.QDRANT_COLLECTION,
            "retrieval": "hybrid (dense + bm25, RRF) + rerank",
            "rerank_candidates": config.RERANK_CANDIDATES,
            "rerank_model": config.RERANK_MODEL if config.COHERE_API_KEY else None,
            "embedding_model": config.EMBEDDING_MODEL,
            "generation_model": config.GENERATION_MODEL,
            "prompt_version": prompt_metadata(RAG_PROMPT_FILE).get("version"),
            "judge_model": JUDGE_MODEL,
        },
    )

    df = results.to_pandas()
    metrics = [c for c in df.columns if c.startswith("feedback.")]
    print(f"\nExamples evaluated: {len(df)}")
    print(df[metrics].mean(numeric_only=True).round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline on a LangSmith dataset.")
    parser.add_argument("--dataset", default=DATASET_NAME)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-concurrency", type=int, default=4, help="keep low to stay under API rate limits")
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N examples")
    parser.add_argument("--experiment-prefix", default="rag-pipeline")
    parser.add_argument("--no-upload", action="store_true", help="run locally without creating a LangSmith experiment")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
