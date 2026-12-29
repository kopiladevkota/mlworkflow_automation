"""Passwords, tokens, API keys and rate limits."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer

from .config import get_config
from .queue import get_redis

hasher = PasswordHasher()
bearer = OAuth2PasswordBearer(tokenUrl="/v1/auth/token")
# Checked when an email is unknown, so that a wrong email takes as long as a wrong password.
DUMMY_HASH = hasher.hash("not a real password")


def hash_password(password: str) -> str:
    return hasher.hash(password)


def check_password(stored: str | None, password: str) -> bool:
    try:
        return hasher.verify(stored or DUMMY_HASH, password) and stored is not None
    except (VerifyMismatchError, InvalidHashError):
        return False


def make_token(user_id: str, kind: str = "access") -> str:
    config = get_config()
    life = timedelta(minutes=config.access_minutes) if kind == "access" else timedelta(days=14)
    issued = datetime.now(UTC)
    return jwt.encode(
        {"sub": user_id, "kind": kind, "iat": issued, "exp": issued + life, "jti": secrets.token_hex(8)},
        config.secret_key,
        "HS256",
    )


def read_token(token: str, kind: str = "access") -> str:
    try:
        claims = jwt.decode(
            token, get_config().secret_key, algorithms=["HS256"], options={"require": ["exp", "sub", "kind"]}
        )
    except jwt.PyJWTError as error:
        raise HTTPException(401, "Sign in again.", headers={"WWW-Authenticate": "Bearer"}) from error
    if claims["kind"] != kind:
        raise HTTPException(401, "That is the wrong kind of token.")
    return claims["sub"]


def current_user(token: str = Depends(bearer)) -> str:
    return read_token(token)


def new_api_key(user_id: str, job_id: str) -> tuple[str, str]:
    """The key names its owner and model, so it routes to the right shard. Only a hash of it is stored."""
    key = f"aml_{user_id}_{job_id}_{secrets.token_urlsafe(24)}"
    return key, hashlib.sha256(key.encode()).hexdigest()


def split_api_key(key: str) -> tuple[str, str]:
    parts = key.split("_", 3)
    if len(parts) != 4 or parts[0] != "aml" or len(parts[1]) != 32 or len(parts[2]) != 32:
        raise HTTPException(401, "That API key is not valid.")
    return parts[1], parts[2]


def api_key_matches(key: str, stored: str | None) -> bool:
    return bool(stored) and hmac.compare_digest(hashlib.sha256(key.encode()).hexdigest(), stored)


# A token bucket, run inside Redis so that all API replicas share one count per caller.
BUCKET = """
local state = redis.call('HMGET', KEYS[1], 'tokens', 'at')
local capacity, rate, now = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local tokens = tonumber(state[1]) or capacity
tokens = math.min(capacity, tokens + math.max(0, now - (tonumber(state[2]) or now)) * rate)
local allowed = tokens >= 1
if allowed then tokens = tokens - 1 end
redis.call('HSET', KEYS[1], 'tokens', tokens, 'at', now)
redis.call('EXPIRE', KEYS[1], math.ceil(capacity / rate) + 1)
return {allowed and 1 or 0, allowed and 0 or math.ceil((1 - tokens) / rate)}
"""


def limit(name: str, capacity: int, per_seconds: float):
    """A FastAPI dependency: `capacity` calls in a burst, refilled evenly over `per_seconds`."""

    def check(request: Request) -> None:
        token = request.headers.get("authorization") or request.headers.get("x-api-key")
        # Callers with credentials are counted by them. Everyone else is counted by address.
        who = (
            hashlib.sha256(token.encode()).hexdigest()[:24]
            if token
            else (request.client.host if request.client else "unknown")
        )
        allowed, wait = get_redis().eval(
            BUCKET, 1, f"limit:{name}:{who}", capacity, capacity / per_seconds, time.time()
        )
        if not allowed:
            raise HTTPException(
                429, f"Too many requests. Try again in {wait} seconds.", headers={"Retry-After": str(wait)}
            )

    return check
