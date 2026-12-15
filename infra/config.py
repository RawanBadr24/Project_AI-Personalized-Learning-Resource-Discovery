"""Application settings loaded from .env and environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
import os
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Central configuration for Groq Cloud LLMs, Search APIs, SQLite, and guardrails."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq Cloud LLM Configuration
    groq_api_key: str =""
    primary_groq_model: str = "openai/gpt-oss-20b"
    backup_groq_model: str = "qwen/qwen3.8-27b"
    llm_temperature: float = 0.0
    groq_max_retries: int = 3

    # Multi-Provider Search APIs
    tavily_api_key: str =""
    youtube_api_key: str =""
    github_token: str = ""

    # Optional LangSmith Observability
    langsmith_tracing: bool = False
    langsmith_endpoint: str = ("https://api.smith.langchain.com")
    langsmith_api_key: str = ""
    langsmith_project: str = "AI-Personalized-Learning-milestone2"

    # Guardrails, Persistence & Runtime
    db_path: Path = Path(os.getenv("DB_PATH", PROJECT_ROOT / "data" / "learners.db"))
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    max_search_attempts: int = 2
    max_agent_steps: int = 12
    app_env: str = "local"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()