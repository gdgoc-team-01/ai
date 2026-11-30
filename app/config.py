from pathlib import Path
from typing import Annotated

from pydantic import Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: SecretStr | None = None
    max_image_bytes: PositiveInt | None = None
    allowed_image_formats: frozenset[str] | None = None
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.6-flash"
    mask_threads: PositiveInt | None = None
    mask_jpeg_quality: Annotated[int, Field(ge=50, le=100)] = 90
    mask_max_bytes: Annotated[int, Field(ge=50_000)] = 1_048_576
    mask_preload: bool = False
