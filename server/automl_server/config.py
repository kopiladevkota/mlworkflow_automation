"""All configuration comes from environment variables, so every replica is identical."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from functools import lru_cache


def _list(name: str, default: str = "") -> list[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


@dataclass(frozen=True)
class Config:
    # One writer URL per shard, separated by commas. Replicas are optional: 'r1|r2' for shard 0, then a comma, then shard 1.
    database_urls: list[str] = field(default_factory=lambda: _list("DATABASE_URLS", "sqlite:///./automl.db"))
    replica_urls: list[list[str]] = field(
        default_factory=lambda: [u.split("|") for u in _list("DATABASE_REPLICA_URLS")]
    )
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    secret_key: str = field(default_factory=lambda: os.getenv("SECRET_KEY", ""))
    # 32 random bytes, base64. Comma-separated to rotate: the first encrypts, all of them decrypt.
    encryption_keys: list[str] = field(default_factory=lambda: _list("ENCRYPTION_KEYS"))
    storage: str = field(default_factory=lambda: os.getenv("STORAGE_URL", "./storage"))
    s3_endpoint: str | None = field(default_factory=lambda: os.getenv("S3_ENDPOINT_URL"))
    cors_origins: list[str] = field(default_factory=lambda: _list("CORS_ORIGINS", "http://localhost:8501"))
    max_upload_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "1024")) * 1024 * 1024)
    max_training_rows: int = field(default_factory=lambda: int(os.getenv("MAX_TRAINING_ROWS", "200000")))
    retention_hours: int = field(default_factory=lambda: int(os.getenv("RETENTION_HOURS", "72")))
    access_minutes: int = field(default_factory=lambda: int(os.getenv("ACCESS_TOKEN_MINUTES", "30")))
    jobs_per_user: int = field(default_factory=lambda: int(os.getenv("JOBS_PER_USER", "3")))
    predictions_per_minute: int = field(default_factory=lambda: int(os.getenv("PREDICTIONS_PER_MINUTE", "600")))
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))


@lru_cache
def get_config() -> Config:
    config = Config()
    if config.environment == "production":
        if len(config.secret_key) < 32 or not config.encryption_keys:
            raise RuntimeError("Set SECRET_KEY (32+ characters) and ENCRYPTION_KEYS before running in production.")
    elif not config.secret_key or not config.encryption_keys:
        raise RuntimeError(
            "SECRET_KEY and ENCRYPTION_KEYS are not set. Run 'make env' to create a .env file with random values."
        )
    return config


def new_secret() -> str:
    return secrets.token_urlsafe(48)
