"""Environment-driven application settings."""

from __future__ import annotations

import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AEGIS_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    project_name: str = "AEGIS Range-Doppler Intelligence"
    environment: str = "development"
    api_v1_str: str = "/api/v1"

    secret_key: str = ""
    access_token_expire_minutes: int = 480
    admin_username: str = "admin"
    admin_password: str = ""
    reset_admin_password: bool = False
    show_demo_credentials: bool = True

    base_dir: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data_lake"
    data_zip: Path = PROJECT_ROOT / "data_lake.zip"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    runtime_dir: Path = PROJECT_ROOT / "runtime"
    db_path: Path = PROJECT_ROOT / "runtime" / "aegis.db"

    model_path: Path = PROJECT_ROOT / "ai_models" / "aegis-rd-v2-3f.onnx"
    model_metadata_path: Path = (
        PROJECT_ROOT / "ai_models" / "aegis-rd-v2-3f_metadata.json"
    )
    model_provider: str = "auto"
    scan_interval_ms: int = 400
    log_interval_seconds: float = 1.0
    session_ttl_seconds: int = 3600
    max_sessions: int = 32
    max_upload_bytes: int = 2_000_000

    allowed_origins: str = ""
    demo_password_default: str = Field(default="aegis-demo-2026", exclude=True)

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"production", "prod"}

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.db_path.as_posix()}"

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]

    @property
    def resolved_secret_key(self) -> str:
        if self.secret_key.strip():
            return self.secret_key.strip()
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        path = self.runtime_dir / ".secret_key"
        if path.exists():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
        value = secrets.token_urlsafe(48)
        path.write_text(value, encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return value

    @property
    def resolved_admin_password(self) -> str:
        if self.admin_password:
            return self.admin_password
        if self.is_production:
            raise RuntimeError(
                "AEGIS_ADMIN_PASSWORD must be set when AEGIS_ENVIRONMENT=production"
            )
        return self.demo_password_default

    def ensure_directories(self) -> None:
        for path in (self.runtime_dir, self.artifacts_dir, self.base_dir / "ai_models"):
            path.mkdir(parents=True, exist_ok=True)

    def model_paths(self) -> tuple[Path, Path]:
        return self.model_path, self.model_metadata_path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
