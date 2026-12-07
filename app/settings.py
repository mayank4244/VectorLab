from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.2"
    hnsw_library: str = ""
    sqlite_path: str = "data/vectordb.sqlite3"
    hnsw_m: int = 12
    hnsw_ef_construction: int = 100
    hnsw_ef_search: int = 64


settings = Settings()
