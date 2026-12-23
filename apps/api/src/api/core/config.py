from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# LangSmith reads LANGSMITH_* straight from os.environ, so export .env for local runs
load_dotenv()


class Config(BaseSettings):
    OPENAI_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    COHERE_API_KEY: str | None = None  # reranking (the Cohere SDK itself only reads CO_API_KEY)

    # RAG
    QDRANT_URL: str = "http://localhost:6333"
    # hybrid collection: dense vector named EMBEDDING_MODEL + sparse vector named SPARSE_VECTOR_NAME
    QDRANT_COLLECTION: str = "Amazon-items-collection-01-hybrid-search"
    # customer reviews (dense vectors + parent_asin), built by notebooks/week4/02-MultipleTools.ipynb
    QDRANT_REVIEWS_COLLECTION: str = "Amazon-items-collection-01-reviews"
    EMBEDDING_MODEL: str = "gemini-embedding-001"  # also the dense vector's name in Qdrant
    EMBEDDING_DIM: int = 3072  # must match the Qdrant collection's vector size
    SPARSE_MODEL: str = "Qdrant/bm25"  # fastembed model for keyword (BM25) vectors
    SPARSE_VECTOR_NAME: str = "bm25"
    GENERATION_MODEL: str = "gemini-3.5-flash"

    # Retrieval: hybrid search returns RERANK_CANDIDATES, the reranker keeps top_k
    PREFETCH_K: int = 20  # candidates per search (dense and BM25) before RRF fusion
    RERANK_CANDIDATES: int = 20
    RERANK_MODEL: str = "rerank-v4.0-pro"

    # Agent conversations (LangGraph checkpoints), Postgres from docker-compose.yml.
    # Local runs use port 5433; docker compose sets the in-network URL (postgres:5432).
    POSTGRES_URI: str = "postgresql://langgraph_user@localhost:5433/langgraph_db"
    # Kept out of the URL: any characters work (no URL encoding) and the URL holds no secret.
    # Required for the agent; set it in .env (docker compose uses it to create the database).
    POSTGRES_PASSWORD: str | None = None

    # Real env vars (docker compose) win; .env is picked up for local runs from the repo root.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


config = Config()
