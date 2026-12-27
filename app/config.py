from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_ignore_empty=True
    )

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_temperature: float | None = None
    qdrant_url: str = "http://localhost:6333"


settings = Settings()
