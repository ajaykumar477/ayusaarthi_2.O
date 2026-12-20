"""Central application settings loaded from environment variables / repository .env."""
from functools import lru_cache
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "Enterprise IT Support RAG"
    app_env: str = "development"

    # --- PostgreSQL: Neon ---
    database_url: str = ""
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 5
    # Recycle connections before managed PostgreSQL services commonly expire them.
    postgres_pool_max_lifetime_seconds: float = 1800.0
    postgres_pool_max_idle_seconds: float = 300.0

    # --- LLM / chat answer generation ---
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = ""
    tavily_api_key: str = ""

    # --- Qdrant Cloud ---
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection_name: str = "enterprise-it-support-kb-v1"

    # --- Remote embedding APIs ---
    embedding_provider: str = "openrouter"
    embedding_fallback_provider: str = ""
    nvidia_api_key: str = ""
    embedding_api_base_url: str = "https://integrate.api.nvidia.com/v1"
    embedding_api_model: str = "nvidia/nemotron-3.5-embed-1b"
    embedding_api_timeout_seconds: float = 90.0
    embedding_document_input_type: str = "passage"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_embedding_model: str = "nvidia/nemotron-3.5-embed-1b"
    openrouter_send_input_type: bool = True
    openrouter_site_url: str = ""
    openrouter_app_name: str = ""
    embedding_dimension: int = 2048
    embedding_batch_size: int = 4

    # --- Retriever ---
    top_k: int = 4
    # Query-time dense candidate pool before lexical/topic re-ranking.
    rag_candidate_k: int = 32
    # Query-time lexical recall against existing chunk_text payloads.
    rag_lexical_search_enabled: bool = True
    rag_lexical_per_term_k: int = 25
    rag_lexical_max_candidates: int = 200
    rag_max_chunks_per_document: int = 3
    max_retries: int = 1
    enable_evidence_grading: bool = False
    enable_web_fallback: bool = False
    enable_web_evidence_grading: bool = False

    # Temporary query-time diagnostics. Does not affect ingestion or stored vectors.
    rag_retrieval_debug: bool = False
    rag_retrieval_excerpt_chars: int = 320

    # --- Admin / CORS ---
    admin_api_key: str = ""
    frontend_origins: str = "http://localhost:3000,http://localhost:5173"

    # --- Local temp / upload paths (temporary only; not durable storage) ---
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")
    drive_temp_dir: str = str(BASE_DIR / "data" / "drive_tmp")

    # --- Google Drive ---
    google_drive_root_folder_id: str = ""
    google_drive_auth_mode: str = "auto"  # auto, service_account or oauth
    google_service_account_json: str = ""  # Put JSON contents in a secret environment variable
    google_service_account_file: str = ""  # Optional local file path; do not commit the file
    google_credentials_file: str = str(BASE_DIR / "credentials.json")
    google_token_file: str = str(BASE_DIR / "token.json")
    # Comma/newline-separated folder IDs or Google Drive folder URLs.
    google_drive_ignored_folder_ids: str = ""

    # --- Ingestion ---
    ingestion_chunk_size: int = 1700
    ingestion_chunk_overlap: int = 120
    drive_delete_policy: str = "mark"  # mark or delete
    drive_sync_interval_hours: int = 24
    # On Render Free, use an external scheduler (e.g. GitHub Actions) rather than a thread.
    drive_sync_scheduler_enabled: bool = False

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        extra="ignore",
        case_sensitive=False,
    )

    @field_validator("embedding_provider")
    @classmethod
    def validate_embedding_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"openrouter", "nvidia"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'openrouter' or 'nvidia'")
        return value

    @field_validator("embedding_fallback_provider")
    @classmethod
    def validate_embedding_fallback_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"", "openrouter", "nvidia"}:
            raise ValueError(
                "EMBEDDING_FALLBACK_PROVIDER must be empty, 'openrouter', or 'nvidia'"
            )
        return value

    @field_validator("openrouter_embedding_model")
    @classmethod
    def reject_openrouter_free_model(cls, value: str) -> str:
        value = value.strip()
        if value.lower().endswith(":free"):
            raise ValueError(
                "OPENROUTER_EMBEDDING_MODEL must not end in ':free'; the free "
                "variant is NVIDIA-hosted and may be unreliable."
            )
        if value != "nvidia/nemotron-3.5-embed-1b":
            raise ValueError(
                "OPENROUTER_EMBEDDING_MODEL must remain "
                "'nvidia/nemotron-3.5-embed-1b' to preserve the Qdrant vector space."
            )
        return value

    @field_validator("embedding_api_model")
    @classmethod
    def preserve_nvidia_embedding_model(cls, value: str) -> str:
        value = value.strip()
        if value != "nvidia/nemotron-3.5-embed-1b":
            raise ValueError(
                "EMBEDDING_API_MODEL must remain 'nvidia/nemotron-3.5-embed-1b' "
                "to preserve the Qdrant vector space."
            )
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
