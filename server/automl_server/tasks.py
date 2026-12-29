"""Background work: training, and deleting data that has expired."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import pickle
import tempfile
import time
import zipfile
from pathlib import Path

from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from automl_agent import Session, __version__
from automl_agent.planner import Settings
from automl_agent.util import AgentError

from .config import get_config
from .db import Dataset, Job, get_shards, now
from .queue import celery, is_cancelled, publish
from .storage import get_vault

log = logging.getLogger("automl.tasks")
LARGE_FILE = 50 * 1024 * 1024


class Cancelled(Exception):
    pass


def folder(user_id: str, dataset_id: str) -> str:
    return f"{user_id}/{dataset_id}"


def fingerprint(sha256: str, settings: dict, budget: str) -> str:
    """The same file, settings and engine always give the same model, so the work is only done once."""
    return hashlib.sha256(json.dumps([sha256, settings, budget, __version__], sort_keys=True).encode()).hexdigest()


def load_session(user_id: str, dataset: Dataset) -> Session:
    session = Session()
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "data"
        with path.open("wb") as target:
            get_vault().copy_to(f"{folder(user_id, dataset.id)}/data", target)
        session.load(path, dataset.name, get_config().max_training_rows)
        session.source = path.read_bytes() if dataset.bytes <= LARGE_FILE else None
    apply_settings(session, dataset.settings)
    return session


def apply_settings(session: Session, saved: dict) -> None:
    if not saved:
        return
    session.target = saved.get("target") or session.target
    session.settings = Settings(
        **{k: saved[k] for k in ("drop", "keep", "formulas", "task", "time_column") if k in saved}
    )


def dump_settings(session: Session) -> dict:
    s = session.settings
    return {
        "target": session.target,
        "drop": s.drop,
        "keep": s.keep,
        "formulas": s.formulas,
        "task": s.task,
        "time_column": s.time_column,
    }


def queue_for(size: int) -> str:
    """Large files get their own queue, so they never hold up everyone else's quick jobs."""
    return "large" if size > LARGE_FILE else "small"


@celery.task(
    name="automl.train",
    bind=True,
    autoretry_for=(OperationalError, ConnectionError, OSError),
    retry_backoff=5,
    retry_jitter=True,
    max_retries=3,
)
def train(self, user_id: str, job_id: str) -> None:
    shards, vault = get_shards(), get_vault()
    with shards.write(user_id) as db:
        job = db.get(Job, job_id)
        if job is None or job.status in {"done", "cancelled"}:
            return  # deleted meanwhile, or this is a repeat delivery of finished work
        job.status = "running"
        dataset = db.get(Dataset, job.dataset_id)
    last_check = 0.0

    def emit(event: str, **data) -> None:
        nonlocal last_check
        if time.monotonic() - last_check > 1:
            last_check = time.monotonic()
            if is_cancelled(job_id):
                raise Cancelled
        publish(job_id, event, data)

    status, error, report = "failed", None, None
    try:
        session = load_session(user_id, dataset)
        apply_settings(session, job.settings)
        report = session.train(job.budget, emit)
        base = f"{folder(user_id, dataset.id)}/{job_id}"
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, content in session.export().items():
                bundle.writestr(name, content)
        vault.put(f"{base}/export.zip", io.BytesIO(archive.getvalue()))
        session.source = None
        vault.put(f"{base}/session", io.BytesIO(pickle.dumps(session)))
        status = "done"
    except Cancelled:
        status = "cancelled"
    except AgentError as problem:
        error = str(problem)
    except SoftTimeLimitExceeded:
        error = "Training took too long. Try a smaller budget or fewer columns."
    except (OperationalError, ConnectionError, OSError):
        raise  # handled by autoretry
    except Exception:
        log.exception("job %s failed", job_id)
        error = "Something went wrong while training. The error was logged."
    with shards.write(user_id) as db:
        job = db.get(Job, job_id)
        if job is not None:
            job.status, job.error, job.report, job.finished_at = status, error, report, now()
    publish(job_id, "end", {"status": status, "error": error})


@celery.task(name="automl.purge")
def purge() -> int:
    """Delete everything past its retention time: files first, then rows."""
    removed = 0
    with get_shards().each() as sessions:
        for db in sessions:
            for dataset in db.scalars(select(Dataset).where(Dataset.expires_at < now()).limit(1000)):
                get_vault().delete_prefix(folder(dataset.user_id, dataset.id))
                for job in db.scalars(select(Job).where(Job.dataset_id == dataset.id)):
                    db.delete(job)
                db.delete(dataset)
                removed += 1
            db.commit()
    log.info("purged %s datasets", removed)
    return removed
