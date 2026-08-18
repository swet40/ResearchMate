from pydantic import BaseSettings

class Settings(BaseSettings):
    gemini_api_key: str | None = None
    gemini_embeddings_model: str | None = None
    chroma_db_dir: str = './data/chroma'
    api_url: str = 'http://localhost:8000'
    log_level: str = 'INFO'
    default_top_k: int = 5
    gemini_model: str | None = 'text-bison-001'
    gemini_api_base: str | None = 'https://generativelanguage.googleapis.com/v1beta2/models'

    class Config:
        env_file = '.env'

settings = Settings()
