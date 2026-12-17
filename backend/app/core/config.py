from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ProofPath AI"
    app_version: str = "0.1.0"
    database_url: str = "sqlite:///./proofpath.db"
    max_upload_size_mb: int = 10
    upload_dir: str = "./uploads"
    backend_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    gemini_api_key: str | None = None
    tavily_api_key: str | None = None
    openai_api_key: str | None = None
    openai_model: str = "gpt-5.4-mini"
    gemini_model: str = "gemini-4-hydrogen"
    gemini_fallback_model: str = "gemini-3.1-flash-lite"
    gemini_timeout_seconds: float = Field(default=45, gt=0, le=300)
    gemini_retry_attempts: int = Field(default=3, ge=1, le=5)
    tavily_search_depth: str = "basic"
    tavily_max_results: int = Field(default=5, ge=1, le=10)
    tavily_timeout_seconds: float = Field(default=20, gt=0, le=120)
    tavily_retry_attempts: int = Field(default=3, ge=1, le=5)
    research_max_queries: int = Field(default=5, ge=1, le=10)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def cors_origins(self) -> list[str]:
        origins = [origin.strip() for origin in self.backend_cors_origins.split(",") if origin.strip()]
        loopback_pairs = {
            "http://localhost:5173": "http://127.0.0.1:5173",
            "http://127.0.0.1:5173": "http://localhost:5173",
        }
        for origin in tuple(origins):
            alias = loopback_pairs.get(origin)
            if alias and alias not in origins:
                origins.append(alias)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
