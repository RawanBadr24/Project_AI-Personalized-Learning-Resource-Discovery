"""Groq Cloud LLM factory and LangSmith environment configuration."""

import os
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from pydantic import BaseModel

from infra.config import Settings, get_settings


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Export LangSmith env vars so LangChain/LangGraph auto-trace every run.

    Returns True when tracing is enabled with an API key, False otherwise.
    """
    cfg = settings or get_settings()

    if not (cfg.langsmith_tracing and cfg.langsmith_api_key):
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    return True


def get_groq_llm(
    settings: Settings | None = None,
    use_backup: bool = False,
) -> BaseChatModel:
    """Create a configured ChatGroq client (primary or backup) and configure LangSmith."""
    cfg = settings or get_settings()
    if not cfg.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in .env, Colab Secrets, or HF Space Secrets."
        )

    configure_langsmith(cfg)

    model_name = cfg.backup_groq_model if use_backup else cfg.primary_groq_model
    reasoning = "none" if use_backup else "low"

    return ChatGroq(
        api_key=cfg.groq_api_key,
        model=model_name,
        temperature=cfg.llm_temperature,
        max_retries=cfg.groq_max_retries,
        reasoning_effort=reasoning,
    )


def get_structured_llm(schema: type[BaseModel], settings: Settings | None = None):
    """Run primary Groq model with JSON schema enforcement and automatic backup fallback."""
    cfg = settings or get_settings()
    primary_chain = get_groq_llm(cfg, use_backup=False).with_structured_output(
        schema, method="json_schema"
    )
    backup_chain = get_groq_llm(cfg, use_backup=True).with_structured_output(schema)
    return primary_chain.with_fallbacks([backup_chain])