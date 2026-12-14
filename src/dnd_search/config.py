"""Application settings, read from environment variables and the local .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: Literal["local", "test", "dev", "prod"] = "local"

    # Database
    database_url: str = "postgresql+psycopg://dnd:dnd@localhost:5433/dnd"

    # Source wiki
    base_url: str = "https://dnd5e.wikidot.com"
    user_agent: str = "dnd-quick-search/0.1 (personal RAG project; polite crawler)"
    crawl_delay_s: float = 1.0  # at most ~1 request per second
    http_timeout_s: float = 20.0
    missing_runs_before_delete: int = 2

    # Models
    google_api_key: SecretStr | None = None
    chat_model: str = "google_genai:gemini-2.5-flash"
    chat_temperature: float = 0.2
    chat_max_output_tokens: int = 800
    # Thinking tokens count against max_output_tokens on models that think. None = the model's default.
    # (The Gemini API currently serves gemini-2.5-flash with a newer model that ignores this.)
    chat_thinking_budget: int | None = None
    chat_timeout_s: float = 60.0
    chat_max_retries: int = 2
    # local: a sentence-transformers model on this machine (free, no API limits; the default)
    # google: Gemini embeddings (free tier: 1,000 requests/day, too few to index the whole wiki)
    # fake: meaningless deterministic vectors, for tests
    embed_provider: Literal["local", "google", "fake"] = "local"
    local_embed_model: str = "BAAI/bge-base-en-v1.5"  # 768 dimensions
    local_embed_device: str | None = None  # None = auto (Apple GPU "mps", CUDA, or CPU)
    local_embed_batch_size: int = 32
    # Instruction bge v1.5 recommends for short search queries (documents are embedded without it)
    local_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embed_model: str = "models/gemini-embedding-001"  # used when embed_provider=google
    embed_dim: int = 768  # must match the vector(768) column in the migration
    embed_batch_size: int = 100
    embed_requests_per_minute: int | None = None  # e.g. 90 on the Gemini free tier; None = no pacing

    # Chunking
    chunk_max_chars: int = 1500
    whole_page_max_chars: int = 4000

    # Retrieval
    retrieval_k: int = 8
    retrieval_candidates: int = 40
    rrf_k: int = 60
    w_fts: float = 0.5  # tuned on eval/golden.jsonl (2026-12-03): best hit@1, hit@5 and MRR
    w_vec: float = 1.0
    title_boost: float = 0.01

    # Snapshot
    snapshot_path: Path = PROJECT_ROOT / "data" / "snapshot" / "pages.jsonl.gz"

    # Web UI: the built frontend (`npm --prefix frontend run build` writes it here)
    web_dist_dir: Path = Path(__file__).resolve().parent / "web" / "dist"

    # API limits
    max_question_chars: int = Field(default=500, ge=1)
    max_k: int = 10

    # Login: one shared password (PLAN.md §7.2). Make a hash with `uv run dnd auth hash-password`.
    auth_enabled: bool = True  # may only be turned off when ENV=local
    app_password_hash: SecretStr | None = None  # argon2id hash; ENV=local falls back to DEV_PASSWORD_HASH
    session_secret: SecretStr | None = None  # signs the login cookie; ENV=local falls back to a random one
    session_max_age_s: int = 7 * 24 * 3600
    password_version: int = 1  # bump to log everyone out (e.g. after changing the password)
    cookie_secure: bool | None = None  # None = secure everywhere except ENV=local (plain http://localhost)

    # Request limits per client IP (in memory, per API process; use Redis once there are several replicas)
    ask_per_minute: int = 10
    ask_per_day: int = 100
    search_per_minute: int = 60
    login_per_minute: int = 5
    login_per_hour: int = 20
    login_failure_delay_s: float = 1.0
    # Answers written by the LLM per day across all users; above it, /ask returns search results only.
    daily_llm_answers: int = 500

    answer_cache_ttl_days: int = 7
    query_log_retention_days: int = 90

    # Query classifiers ("System 1", PLAN.md §14): logged next to every question, never in its way.
    # Classifier names: rules (local), clef (Cloudflare Workers AI decision model), jev (TypeSafe, paid).
    intent_classifiers: str = "rules,clef"  # comma-separated; empty turns classification off
    intent_active: str = "clef"  # tags traces and is what `dnd stats intents` reports; others run in shadow mode
    intent_timeout_s: float = 5.0
    # clef-2: 0.99 on the intent eval, ~16 neurons a question (~600 a day free). clef-flash (9B): 0.95, ~2.5
    # neurons (~3,900 a day free). Past the free 10k neurons/day, Workers Free fails (logged as 'unknown').
    intent_clef_model: str = "clef-2"
    # The stopper: Clef calls stop for the rest of the UTC day once this many neurons are used (the free
    # allocation is 10,000 a day per account; the rest is headroom). 0 stops Clef calls entirely.
    intent_clef_daily_neurons: float = Field(default=9000, ge=0)
    intent_jev_model: str = "jev-latest"
    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None  # a token with Workers AI Read + Edit
    typesafe_api_key: SecretStr | None = None

    # Langfuse tracing (observability.py): on when both keys are set, a no-op otherwise.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com", validation_alias=AliasChoices("langfuse_base_url", "langfuse_host")
    )
    langfuse_sample_rate: float = Field(default=1.0, ge=0, le=1)  # share of questions traced


# Hash of the password "dev", used only when ENV=local and APP_PASSWORD_HASH is not set.
DEV_PASSWORD_HASH = "$argon2id$v=19$m=65536,t=3,p=4$iiZ6D9MI34jc04OTJa1yCw$+7H0Dwba96DcQyFf0ERXg/VKJ6YlVxo+SVlUt9u68Ag"


@lru_cache
def get_settings() -> Settings:
    return Settings()
