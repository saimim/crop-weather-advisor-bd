"""Central settings, loaded once from `.env` (via python-dotenv) and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(key: str, default: str = "") -> str:
    value = os.getenv(key)
    return default if value is None or value.strip() == "" else value.strip()


def _env_bool(key: str, default: bool) -> bool:
    return _env(key, str(default)).lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, str(default)))
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(float(_env(key, str(default))))
    except ValueError:
        return default


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openrouter").lower())
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"))
    openrouter_model: str = field(default_factory=lambda: _env("OPENROUTER_MODEL", "openrouter/free"))
    openrouter_fallback_models: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip() for m in _env("OPENROUTER_FALLBACK_MODELS").split(",") if m.strip()
        )
    )
    openrouter_base_url: str = field(
        default_factory=lambda: _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    )
    lmstudio_base_url: str = field(default_factory=lambda: _env("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"))
    lmstudio_model: str = field(default_factory=lambda: _env("LMSTUDIO_MODEL", "local-model"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:3b"))
    custom_base_url: str = field(default_factory=lambda: _env("CUSTOM_BASE_URL"))
    custom_api_key: str = field(default_factory=lambda: _env("CUSTOM_API_KEY"))
    custom_model: str = field(default_factory=lambda: _env("CUSTOM_MODEL"))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.3))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 1400))
    llm_timeout: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT", 90))

    # App
    app_host: str = field(default_factory=lambda: _env("APP_HOST", "127.0.0.1"))
    app_port: int = field(default_factory=lambda: _env_int("APP_PORT", 8050))
    app_debug: bool = field(default_factory=lambda: _env_bool("APP_DEBUG", True))
    default_language: str = field(default_factory=lambda: _env("DEFAULT_LANGUAGE", "bn").lower())
    default_district: str = field(default_factory=lambda: _env("DEFAULT_DISTRICT", "Bogura"))
    default_crop: str = field(default_factory=lambda: _env("DEFAULT_CROP", "boro").lower())

    # Data
    data_dir: Path = field(default_factory=lambda: _resolve(_env("DATA_DIR", "data")))
    geojson_path: Path = field(
        default_factory=lambda: _resolve(_env("GEOJSON_PATH", "data/geo/bd_districts.geojson"))
    )
    # tiles = interactive street map (needs internet); offline = plain map that works without internet
    map_mode: str = field(default_factory=lambda: _env("MAP_MODE", "tiles").lower())
    geojson_name_field: str = field(default_factory=lambda: _env("GEOJSON_NAME_FIELD", "ADM2_EN"))
    # Refresh recent weather + forecast in the background when the app starts and the data is old
    auto_refresh: bool = field(default_factory=lambda: _env_bool("AUTO_REFRESH", True))
    enable_scheduler: bool = field(default_factory=lambda: _env_bool("ENABLE_SCHEDULER", False))
    scheduler_hour: int = field(default_factory=lambda: _env_int("SCHEDULER_HOUR", 2))

    # Derived paths
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def knowledge_dir(self) -> Path:
        return self.data_dir / "knowledge"

    @property
    def fonts_dir(self) -> Path:
        return self.data_dir / "fonts"

    @property
    def weather_path(self) -> Path:
        return self.processed_dir / "weather_daily.parquet"

    @property
    def yields_path(self) -> Path:
        return self.processed_dir / "yields.parquet"

    @property
    def prices_path(self) -> Path:
        return self.processed_dir / "prices.parquet"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "yield_model.joblib"


SETTINGS = Settings()
