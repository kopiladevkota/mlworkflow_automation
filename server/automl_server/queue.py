"""Redis: the job queue's broker, live progress, cancellation flags and shared limits."""

from __future__ import annotations

import json
from functools import lru_cache

import redis
from celery import Celery

from .config import get_config

EVENT_LIFE = 24 * 3600


@lru_cache
def get_redis() -> redis.Redis:
    return redis.Redis.from_url(
        get_config().redis_url, decode_responses=True, health_check_interval=30, socket_timeout=35
    )


def make_celery() -> Celery:
    app = Celery("automl", broker=get_config().redis_url, include=["automl_server.tasks"])
    app.conf.update(
        task_ignore_result=True,  # results live in the database
        task_acks_late=True,  # a job is only ticked off once it has finished,
        task_reject_on_worker_lost=True,  # so a crashed worker's job goes to another one
        worker_prefetch_multiplier=1,  # long jobs: take one at a time
        task_soft_time_limit=1500,
        task_time_limit=1560,
        broker_transport_options={"visibility_timeout": 3600},
        broker_connection_retry_on_startup=True,
        task_routes={"automl.train": {"queue": "small"}, "automl.purge": {"queue": "small"}},
        beat_schedule={"purge-expired-data": {"task": "automl.purge", "schedule": 900.0}},
    )
    return app


celery = make_celery()


def publish(job_id: str, event: str, data: dict) -> None:
    key = f"job:{job_id}:events"
    pipe = get_redis().pipeline()
    pipe.xadd(key, {"event": event, "data": json.dumps(data)}, maxlen=2000, approximate=True)
    pipe.expire(key, EVENT_LIFE)
    pipe.execute()


def events_after(job_id: str, last: str = "0", wait_ms: int = 15000) -> list[tuple[str, str, str]]:
    """Events since `last`, waiting for one if there are none. Any API replica can serve any job."""
    found = get_redis().xread({f"job:{job_id}:events": last}, count=200, block=wait_ms)
    return [(i, f["event"], f["data"]) for _, items in found or [] for i, f in items]


def request_cancel(job_id: str) -> None:
    get_redis().set(f"job:{job_id}:cancel", 1, ex=EVENT_LIFE)


def is_cancelled(job_id: str) -> bool:
    return bool(get_redis().exists(f"job:{job_id}:cancel"))
