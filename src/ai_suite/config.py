from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    llm_provider: str = "mock"  # "mock" | "openai"
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"

    vector_store_driver: str = "qdrant_memory"  # "qdrant_memory" | "qdrant" | "pgvector"
    qdrant_url: str = "http://localhost:6333"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/ai_suite"

    min_relevance_score: float = 0.22
    top_k_chunks: int = 4

    duckdb_path: str = ":memory:"
    report_output_dir: Path = Path("./artifacts/reports")
    slack_webhook_url: str = ""
    alert_email_to: str = "ops@company.local"
    etl_schedule_interval_sec: int = 86400


def get_settings() -> Settings:
    return Settings()
