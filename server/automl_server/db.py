"""Relational storage, sharded by user, with reads sent to replicas.

Every row belongs to one user and lives on that user's shard, so no query ever
crosses shards. The shard is picked by rendezvous hashing: adding a shard moves
only about 1/n of users, instead of nearly all of them as `hash % n` would.
"""

from __future__ import annotations

import hashlib
import random
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache

from sqlalchemy import JSON, BigInteger, DateTime, ForeignKey, Index, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool

from .config import get_config

USER_NAMESPACE = uuid.UUID("6f6d0f5e-3f0c-4c0b-9d5b-0a9e7f1c2b11")


def now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def new_id() -> str:
    return uuid.uuid4().hex


def user_id_for(email: str) -> str:
    """The id is derived from the email, so signing in finds the right shard without a lookup table."""
    return uuid.uuid5(USER_NAMESPACE, email.strip().lower()).hex


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    overview: Mapped[dict] = mapped_column(JSON)
    settings: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    expires_at: Mapped[datetime] = mapped_column(DateTime, index=True)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("jobs_by_user_status", "user_id", "status"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(12), default="queued")  # queued, running, done, failed, cancelled
    budget: Mapped[str] = mapped_column(String(12))
    settings: Mapped[dict] = mapped_column(JSON, default=dict)
    fingerprint: Mapped[str] = mapped_column(String(64), index=True)
    report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    api_key_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Audit(Base):
    __tablename__ = "audit"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(String(32), index=True)
    action: Mapped[str] = mapped_column(String(40))
    subject: Mapped[str] = mapped_column(String(80))
    at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Shards:
    def __init__(self, writers: list[str], replicas: list[list[str]] | None = None):
        self.names = [f"shard-{i}" for i in range(len(writers))]
        self.writers = [self._engine(url) for url in writers]
        replicas = replicas or []
        self.readers = [
            [self._engine(u) for u in (replicas[i] if i < len(replicas) else []) if u] or [self.writers[i]]
            for i in range(len(writers))
        ]

    @staticmethod
    def _engine(url: str):
        if url.startswith("sqlite"):
            return create_engine(url, poolclass=NullPool, connect_args={"timeout": 15})
        return create_engine(url, pool_size=5, max_overflow=10, pool_pre_ping=True, pool_recycle=1800)

    def index(self, user_id: str) -> int:
        weights = [hashlib.blake2b(f"{name}:{user_id}".encode(), digest_size=8).digest() for name in self.names]
        return max(range(len(weights)), key=weights.__getitem__)

    def create_all(self) -> None:
        for engine in self.writers:
            Base.metadata.create_all(engine)

    @contextmanager
    def write(self, user_id: str) -> Iterator[Session]:
        with Session(self.writers[self.index(user_id)], expire_on_commit=False) as session, session.begin():
            yield session

    @contextmanager
    def read(self, user_id: str, fresh: bool = False) -> Iterator[Session]:
        """Read from a replica. `fresh=True` uses the writer, for reads that must see a write just made."""
        shard = self.index(user_id)
        engine = self.writers[shard] if fresh else random.choice(self.readers[shard])  # noqa: S311 - load spreading, not security
        with Session(engine, expire_on_commit=False) as session:
            yield session

    @contextmanager
    def each(self) -> Iterator[list[Session]]:
        """One writer session per shard, for maintenance only."""
        sessions = [Session(engine) for engine in self.writers]
        try:
            yield sessions
        finally:
            for session in sessions:
                session.close()


@lru_cache
def get_shards() -> Shards:
    config = get_config()
    return Shards(config.database_urls, config.replica_urls)
