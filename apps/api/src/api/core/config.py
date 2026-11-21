from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# LangSmith reads LANGSMITH_* straight from os.environ, so export .env for local runs
load_dotenv()


class Config(BaseSettings):
    OPENAI_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None

    # RAG
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "Amazon_items_collection-00"
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIM: int = 3072  # must match the Qdrant collection's vector size
    GENERATION_MODEL: str = "gemini-3.5-flash"

    # Real env vars (docker compose) win; .env is picked up for local runs from the repo root.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


config = Config()
