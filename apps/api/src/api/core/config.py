from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    OPENAI_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None

    # Real env vars (docker compose) win; .env is picked up for local runs from the repo root.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


config = Config()
