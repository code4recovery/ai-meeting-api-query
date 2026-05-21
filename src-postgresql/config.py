"""
config.py — Centralised settings loaded from .env
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Gemini ────────────────────────────────────────────────────────────────
    gemini_api_key:         str = Field(...,                    alias="GEMINI_API_KEY")
    gemini_model:           str = Field("gemini-2.5-flash",     alias="GEMINI_MODEL")
    gemini_embedding_model: str = Field("gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL")
    embedding_dimensions:   int = Field(3072,                   alias="EMBEDDING_DIMENSIONS")

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    pg_dsn: str = Field(..., alias="PG_DSN")

    # ── RAG ───────────────────────────────────────────────────────────────────
    rag_top_k:      int = Field(8,    alias="RAG_TOP_K")
    rag_max_tokens: int = Field(1024, alias="RAG_MAX_TOKENS")

    # ── API server ────────────────────────────────────────────────────────────
    api_host: str = Field("127.0.0.1", alias="API_HOST")
    api_port: int = Field(8004       , alias="API_PORT")


settings = Settings()
