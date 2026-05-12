from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    tavily_api_key: str = "dummy_tavily_key_replace_with_real_key"

    llm_model: str = "qwen2.5"
    llm_temperature: float = 0.0

    vector_store_path: str = "./vector_store"


settings = Settings()  # type: ignore[call-arg]
