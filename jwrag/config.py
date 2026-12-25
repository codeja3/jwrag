import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


@dataclass
class Config:
    engine_type: str
    embedding_model: str
    synthesis_model: str
    cloud_api_key: str | None
    base_url: str
    triage_model: str = "strands-decider:2b-mlx-bf16"
    recency_years: int = 3


def load_config() -> Config:
    """Loads local or cloud runtime configuration from environment / .env."""
    load_dotenv(Path(".env"))

    engine_type = os.getenv("JWRAG_ENGINE", "local").lower()
    recency_years = int(os.getenv("JWRAG_RECENCY_YEARS", "3"))

    if engine_type == "local":
        embedding_model = os.getenv("JWRAG_EMBEDDING_MODEL", "qwen3-embedding:4b")
        synthesis_model = os.getenv("JWRAG_SYNTHESIS_MODEL", "gemma4:26b-mlx")
        triage_model = os.getenv("JWRAG_TRIAGE_MODEL", "strands-decider:2b-mlx-bf16")
        base_url = os.getenv("JWRAG_BASE_URL", "http://localhost:11434")
        cloud_api_key = None
    elif engine_type == "cloud":
        embedding_model = os.getenv("JWRAG_EMBEDDING_MODEL", "text-embedding-3-small")
        synthesis_model = os.getenv("JWRAG_SYNTHESIS_MODEL", "gpt-6.2-sol")
        triage_model = os.getenv("JWRAG_TRIAGE_MODEL", "gemini-decision-2")
        base_url = os.getenv("JWRAG_BASE_URL", "https://api.openai.com/v1")
        cloud_api_key = os.getenv("JWRAG_CLOUD_API_KEY")
        if not cloud_api_key:
            raise ValueError("JWRAG_CLOUD_API_KEY must be set when using cloud engine")
    else:
        raise ValueError(f"Unknown engine type: {engine_type}. Must be 'local' or 'cloud'.")

    return Config(
        engine_type=engine_type,
        embedding_model=embedding_model,
        synthesis_model=synthesis_model,
        cloud_api_key=cloud_api_key,
        base_url=base_url,
        triage_model=triage_model,
        recency_years=recency_years,
    )
