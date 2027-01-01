from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASAS_", env_file=".env", extra="ignore")

    model_id: str = ""
    model_revision: str | None = None
    dry_run: bool = True
    device: str = "auto"
    dtype: str = "auto"
    load_in_4bit: bool = True
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    host: str = "127.0.0.1"
    port: int = 8000


settings = Settings()
