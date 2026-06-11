from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    google_api_key: str
    google_api_key_generation: str = ""

    similarity_threshold: float = 0.92
    top_k: int = 10
    min_chunk_length: int = 80
    chunk_size: int = 400
    chunk_overlap: int = 80
    upload_dir: str = "uploads"
    faiss_dir: str = "faiss_store"

    class Config:
        env_file = (".env", "../.env")
        extra = "ignore"


settings = Settings()

Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
Path(settings.faiss_dir).mkdir(parents=True, exist_ok=True)


def get_generation_key() -> str:
    """Return generation key if set, otherwise fall back to main key."""
    return settings.google_api_key_generation or settings.google_api_key
