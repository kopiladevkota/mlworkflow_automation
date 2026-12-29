"""The HTTP API. It holds no state of its own, so any number of copies can run side by side."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import pickle
import re
import tempfile
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from automl_agent import Session, __version__
from automl_agent.agent import answer, plan_question
from automl_agent.llm import LLM, ask_llm
from automl_agent.util import AgentError

from .config import get_config
from .db import Audit, Dataset, Job, User, get_shards, now, user_id_for
from .queue import events_after, get_redis, publish, request_cancel
from .security import (
    api_key_matches,
    check_password,
    current_user,
    hash_password,
    limit,
    make_token,
    new_api_key,
    read_token,
    split_api_key,
)
from .storage import get_vault
from .tasks import dump_settings, fingerprint, folder, load_session, queue_for, train

log = logging.getLogger("automl.api")
REQUESTS = Counter("http_requests_total", "Requests", ["method", "route", "status"])
LATENCY = Histogram("http_request_seconds", "Latency", ["route"])
PREDICTIONS = Counter("predictions_total", "Rows predicted")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_shards().create_all()
    yield


app = FastAPI(
    title="AutoML Agent",
    version=__version__,
    lifespan=lifespan,
    description="Glass-box, conversational AutoML. Developed by Kopila Devkota.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_config().cors_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)

UserId = Annotated[str, Depends(current_user)]


@app.middleware("http")
async def observe(request: Request, call_next):
    started, request_id = time.perf_counter(), uuid.uuid4().hex[:12]
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request %s failed", request_id)
        response = JSONResponse({"detail": f"Something went wrong. Reference: {request_id}"}, 500)
    route = getattr(request.scope.get("route"), "path", "unmatched")
    REQUESTS.labels(request.method, route, response.status_code).inc()
    LATENCY.labels(route).observe(time.perf_counter() - started)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(AgentError)
async def agent_error(_request: Request, error: AgentError):
    return JSONResponse({"detail": str(error)}, 422)


# ---- health -------------------------------------------------------------------


@app.get("/health/live", tags=["health"])
def live():
    return {"status": "ok", "version": __version__}


@app.get("/health/ready", tags=["health"])
def ready():
    """Ready only when this replica can reach Redis and every shard."""
    checks = {}
    try:
        checks["redis"] = bool(get_redis().ping())
    except Exception:  # noqa: BLE001
        checks["redis"] = False
    for name, engine in zip(get_shards().names, get_shards().writers, strict=True):
        try:
            with engine.connect() as connection:
                connection.execute(text("select 1"))
            checks[name] = True
        except Exception:  # noqa: BLE001
            checks[name] = False
    return JSONResponse({"ready": all(checks.values()), "checks": checks}, 200 if all(checks.values()) else 503)


@app.get("/metrics", tags=["health"], include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---- accounts -----------------------------------------------------------------


class Registration(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    password: str = Field(min_length=10, max_length=200)


def tokens(user_id: str) -> dict:
    return {
        "access_token": make_token(user_id),
        "refresh_token": make_token(user_id, "refresh"),
        "token_type": "bearer",
    }


@app.post("/v1/auth/register", status_code=201, tags=["accounts"], dependencies=[Depends(limit("auth", 10, 60))])
def register(body: Registration):
    user_id = user_id_for(body.email)
    try:
        with get_shards().write(user_id) as db:
            db.add(User(id=user_id, email=body.email.strip().lower(), password_hash=hash_password(body.password)))
    except IntegrityError as error:
        raise HTTPException(409, "That email already has an account.") from error
    return tokens(user_id)


@app.post("/v1/auth/token", tags=["accounts"], dependencies=[Depends(limit("auth", 10, 60))])
def sign_in(form: Annotated[OAuth2PasswordRequestForm, Depends()]):
    user_id = user_id_for(form.username)
    with get_shards().read(user_id, fresh=True) as db:
        user = db.get(User, user_id)
    if not check_password(user.password_hash if user else None, form.password):
        raise HTTPException(401, "Wrong email or password.")
    return tokens(user_id)


class Refresh(BaseModel):
    refresh_token: str


@app.post("/v1/auth/refresh", tags=["accounts"])
def refresh(body: Refresh):
    return {"access_token": make_token(read_token(body.refresh_token, "refresh")), "token_type": "bearer"}


@app.delete("/v1/account", status_code=204, tags=["accounts"])
def delete_account(user_id: UserId):
    """Remove the account and everything in it."""
    with get_shards().write(user_id) as db:
        for model in (Job, Dataset, Audit):
            for row in db.scalars(select(model).where(model.user_id == user_id)):
                db.delete(row)
            db.flush()
        user = db.get(User, user_id)
        if user:
            db.delete(user)
    get_vault().delete_prefix(user_id)


def audit(db, user_id: str, action: str, subject: str) -> None:
    db.add(Audit(user_id=user_id, action=action, subject=subject))


# ---- datasets -----------------------------------------------------------------


def dataset_view(d: Dataset, full: bool = False) -> dict:
    view = {
        "id": d.id,
        "name": d.name,
        "bytes": d.bytes,
        "rows": d.overview["profile"]["rows_total"],
        "columns": d.overview["profile"]["n_columns"],
        "settings": d.settings,
        "created_at": d.created_at,
        "expires_at": d.expires_at,
    }
    return view | {"overview": d.overview} if full else view


def owned(db, model, item_id: str, user_id: str):
    """Fetch a row only if it belongs to the caller. Someone else's row looks exactly like a missing one."""
    item = db.get(model, item_id)
    if item is None or item.user_id != user_id:
        raise HTTPException(404, "Not found.")
    return item


@app.post("/v1/datasets", status_code=201, tags=["datasets"], dependencies=[Depends(limit("upload", 20, 600))])
def upload(user_id: UserId, file: Annotated[UploadFile, File()]):
    """Stream a CSV, TSV or Excel file to encrypted storage and profile it."""
    config = get_config()
    name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "data.csv").name)[:120] or "data.csv"
    digest, size = hashlib.sha256(), 0
    with tempfile.NamedTemporaryFile() as temporary:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > config.max_upload_bytes:
                raise HTTPException(413, f"Files can be up to {config.max_upload_bytes // 1024**2} MB.")
            digest.update(chunk)
            temporary.write(chunk)
        temporary.flush()
        session = Session()
        overview = session.load(temporary.name, name, config.max_training_rows)
        dataset = Dataset(
            id=uuid.uuid4().hex,
            user_id=user_id,
            name=name,
            bytes=size,
            sha256=digest.hexdigest(),
            overview=overview,
            settings=dump_settings(session),
            expires_at=now() + timedelta(hours=config.retention_hours),
        )
        temporary.seek(0)
        get_vault().put(f"{folder(user_id, dataset.id)}/data", temporary)
    with get_shards().write(user_id) as db:
        db.add(dataset)
        audit(db, user_id, "dataset.upload", dataset.id)
    return dataset_view(dataset, full=True)


@app.get("/v1/datasets", tags=["datasets"])
def list_datasets(user_id: UserId):
    with get_shards().read(user_id) as db:
        return [
            dataset_view(d)
            for d in db.scalars(
                select(Dataset).where(Dataset.user_id == user_id).order_by(Dataset.created_at.desc()).limit(100)
            )
        ]


@app.get("/v1/datasets/{dataset_id}", tags=["datasets"])
def get_dataset(user_id: UserId, dataset_id: str):
    with get_shards().read(user_id, fresh=True) as db:
        return dataset_view(owned(db, Dataset, dataset_id, user_id), full=True)


@app.delete("/v1/datasets/{dataset_id}", status_code=204, tags=["datasets"])
def delete_dataset(user_id: UserId, dataset_id: str):
    with get_shards().write(user_id) as db:
        dataset = owned(db, Dataset, dataset_id, user_id)
        for job in db.scalars(select(Job).where(Job.dataset_id == dataset_id)):
            request_cancel(job.id)
            db.delete(job)
        db.flush()
        db.delete(dataset)
        audit(db, user_id, "dataset.delete", dataset_id)
    get_vault().delete_prefix(folder(user_id, dataset_id))


# ---- sessions kept warm in memory ------------------------------------------------


class SessionCache:
    """The few most recent sessions. It only saves time: any replica can rebuild any session from storage."""

    def __init__(self, size: int = 8):
        self.size, self.items, self.lock = size, OrderedDict(), Lock()

    def get(self, key: tuple, build) -> tuple[Session, Lock]:
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        made = (build(), Lock())
        with self.lock:
            made = self.items.setdefault(key, made)
            while len(self.items) > self.size:
                self.items.popitem(last=False)
        return made


sessions = SessionCache()
one_at_a_time = Lock()


def model_session(user_id: str, job: Job) -> tuple[Session, Lock]:
    def build() -> Session:
        # Only this server writes these files, and AES-GCM rejects any that were altered, so unpickling them is safe.
        session = pickle.loads(get_vault().read(f"{folder(user_id, job.dataset_id)}/{job.id}/session"))  # noqa: S301
        session.use_one_thread()
        return session

    return sessions.get(("job", job.id), build)


# ---- chat ---------------------------------------------------------------------


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    job_id: str | None = None


@app.post("/v1/datasets/{dataset_id}/chat", tags=["chat"], dependencies=[Depends(limit("chat", 40, 60))])
def chat(user_id: UserId, dataset_id: str, body: Message):
    """Ask about the data or a trained model. Asking for training queues a job instead of blocking."""
    with get_shards().read(user_id, fresh=True) as db:
        dataset = owned(db, Dataset, dataset_id, user_id)
        job = owned(db, Job, body.job_id, user_id) if body.job_id else None
    if job and (job.status != "done" or job.dataset_id != dataset_id):
        raise HTTPException(409, "That model is not ready.")
    state = hashlib.sha256(json.dumps(dataset.settings, sort_keys=True).encode()).hexdigest()
    session, lock = (
        model_session(user_id, job)
        if job
        else sessions.get(("data", dataset_id, state), lambda: load_session(user_id, dataset))
    )
    with lock:
        try:
            tool, args = plan_question(session, body.text)
        except AgentError:
            tool, args = "", {}
        if tool == "train":
            queued = create_job(user_id, JobRequest(dataset_id=dataset_id, budget=args.get("budget", "quick")))
            return {
                "text": "Training has started.",
                "blocks": [],
                "trace": [{"tool": tool, "args": args}],
                "changed": ["job"],
                "job": queued,
            }
        llm = LLM.from_env()
        reply = ask_llm(session, body.text, llm) if llm else answer(session, body.text)
        settings = dump_settings(session)
    if "settings" in reply["changed"]:
        with get_shards().write(user_id) as db:
            owned(db, Dataset, dataset_id, user_id).settings = settings
    return reply


# ---- jobs and models ------------------------------------------------------------


class JobRequest(BaseModel):
    dataset_id: str
    target: str | None = None
    budget: Literal["quick", "balanced", "thorough"] = "quick"
    drop: list[str] | None = None


def job_view(job: Job, full: bool = False) -> dict:
    view = {
        "id": job.id,
        "dataset_id": job.dataset_id,
        "status": job.status,
        "budget": job.budget,
        "error": job.error,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "deployed": bool(job.api_key_hash),
        "target": job.settings.get("target"),
    }
    if job.report:
        view |= {
            "verdict": job.report["verdict"],
            "score": job.report["evaluation"]["score"],
            "metric": job.report["evaluation"]["metric"],
            "model": job.report["model"]["label"],
        }
    return view | {"report": job.report} if full else view


@app.post("/v1/jobs", status_code=202, tags=["jobs"], dependencies=[Depends(limit("train", 20, 600))])
def create_job(user_id: UserId, body: JobRequest):
    config = get_config()
    with get_shards().write(user_id) as db:
        dataset = owned(db, Dataset, body.dataset_id, user_id)
        settings = {
            **dataset.settings,
            **({"target": body.target} if body.target else {}),
            **({"drop": body.drop} if body.drop is not None else {}),
        }
        columns = {c["name"] for c in dataset.overview["profile"]["columns"]}
        if settings.get("target") not in columns:
            raise HTTPException(422, "Choose a target column from the table.")
        mark = fingerprint(dataset.sha256, settings, body.budget)
        done = db.scalars(
            select(Job).where(Job.dataset_id == dataset.id, Job.fingerprint == mark, Job.status == "done").limit(1)
        ).first()
        if done:
            return job_view(done) | {"cached": True}
        active = db.scalar(
            select(func.count()).select_from(Job).where(Job.user_id == user_id, Job.status.in_(["queued", "running"]))
        )
        if active >= config.jobs_per_user:
            raise HTTPException(429, f"You already have {active} jobs waiting or running.")
        job = Job(
            id=uuid.uuid4().hex,
            user_id=user_id,
            dataset_id=dataset.id,
            budget=body.budget,
            settings=settings,
            fingerprint=mark,
            status="queued",
            created_at=now(),
        )
        db.add(job)
        audit(db, user_id, "job.create", job.id)
        size = dataset.bytes
    publish(job.id, "queued", {})
    train.apply_async(args=[user_id, job.id], queue=queue_for(size))
    return job_view(job)


@app.get("/v1/jobs", tags=["jobs"])
def list_jobs(user_id: UserId, dataset_id: str | None = None):
    with get_shards().read(user_id) as db:
        found = select(Job).where(Job.user_id == user_id).order_by(Job.created_at.desc()).limit(100)
        return [job_view(j) for j in db.scalars(found.where(Job.dataset_id == dataset_id) if dataset_id else found)]


@app.get("/v1/jobs/{job_id}", tags=["jobs"])
def get_job(user_id: UserId, job_id: str):
    with get_shards().read(user_id, fresh=True) as db:
        return job_view(owned(db, Job, job_id, user_id), full=True)


@app.get("/v1/jobs/{job_id}/events", tags=["jobs"])
def job_events(user_id: UserId, job_id: str, last_event_id: Annotated[str | None, Header()] = None):
    """Live progress as server-sent events. Reconnecting with Last-Event-ID resumes where it stopped."""
    with get_shards().read(user_id, fresh=True) as db:
        owned(db, Job, job_id, user_id)
    start = last_event_id if last_event_id and re.fullmatch(r"\d+-\d+", last_event_id) else "0"

    def stream() -> Iterator[str]:
        last, deadline = start, time.monotonic() + 1800
        while time.monotonic() < deadline:
            found = events_after(job_id, last)
            if not found:
                yield ": waiting\n\n"
            for last, event, data in found:
                yield f"id: {last}\nevent: {event}\ndata: {data}\n\n"
                if event == "end":
                    return

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.delete("/v1/jobs/{job_id}", tags=["jobs"])
def cancel_job(user_id: UserId, job_id: str):
    request_cancel(job_id)
    with get_shards().write(user_id) as db:
        job = owned(db, Job, job_id, user_id)
        if job.status == "queued":
            job.status, job.finished_at = "cancelled", now()
            publish(job_id, "end", {"status": "cancelled", "error": None})
        return job_view(job)


def finished(user_id: str, job_id: str) -> Job:
    with get_shards().read(user_id, fresh=True) as db:
        job = owned(db, Job, job_id, user_id)
    if job.status != "done":
        raise HTTPException(409, "That model is not ready.")
    return job


@app.get("/v1/jobs/{job_id}/export", tags=["models"])
def export(user_id: UserId, job_id: str):
    """Script, notebook, model, service and model card in one zip."""
    job = finished(user_id, job_id)
    data = get_vault().read(f"{folder(user_id, job.dataset_id)}/{job.id}/export.zip")
    return StreamingResponse(
        io.BytesIO(data),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="automl-{job.id[:8]}.zip"'},
    )


@app.post("/v1/jobs/{job_id}/drift", tags=["models"])
def check_drift(user_id: UserId, job_id: str, file: Annotated[UploadFile, File()]):
    """Compare new data with the data this model learned from."""
    session, lock = model_session(user_id, finished(user_id, job_id))
    data = file.file.read(50 * 1024 * 1024 + 1)
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(413, "Send at most 50 MB for a drift check.")
    with lock:
        return session.drift(data, file.filename or "new.csv")


@app.post("/v1/jobs/{job_id}/predict", tags=["models"])
def predict_table(user_id: UserId, job_id: str, file: Annotated[UploadFile, File()]):
    """Send a file of new rows, get it back with predictions added (in `csv`)."""
    session, lock = model_session(user_id, finished(user_id, job_id))
    data = file.file.read(100 * 1024 * 1024 + 1)
    if len(data) > 100 * 1024 * 1024:
        raise HTTPException(413, "Send at most 100 MB of new rows at a time.")
    with lock:
        return session.predict_file(data, file.filename or "new.csv")


@app.post("/v1/jobs/{job_id}/deploy", status_code=201, tags=["models"])
def deploy(user_id: UserId, job_id: str):
    """Give the model a public endpoint with its own key. The key is shown once. Deploying again replaces it."""
    finished(user_id, job_id)
    key, digest = new_api_key(user_id, job_id)
    with get_shards().write(user_id) as db:
        owned(db, Job, job_id, user_id).api_key_hash = digest
        audit(db, user_id, "model.deploy", job_id)
    return {"url": "/v1/predict", "api_key": key, "header": "X-API-Key"}


@app.delete("/v1/jobs/{job_id}/deploy", status_code=204, tags=["models"])
def undeploy(user_id: UserId, job_id: str):
    with get_shards().write(user_id) as db:
        owned(db, Job, job_id, user_id).api_key_hash = None
        audit(db, user_id, "model.undeploy", job_id)


@app.post(
    "/v1/predict", tags=["models"], dependencies=[Depends(limit("predict", get_config().predictions_per_minute, 60))]
)
def predict(records: list[dict], x_api_key: Annotated[str, Header()]):
    """Predict up to 1,000 rows with a deployed model."""
    if not 0 < len(records) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 rows.")
    user_id, job_id = split_api_key(x_api_key)
    with get_shards().read(user_id) as db:
        job = db.get(Job, job_id)
    if job is None or not api_key_matches(x_api_key, job.api_key_hash):
        raise HTTPException(401, "That API key is not valid.")
    session, _ = model_session(user_id, job)
    PREDICTIONS.inc(len(records))
    # Python runs one thread at a time. Taking turns beats 40 threads fighting over the interpreter.
    with one_at_a_time:
        return session.predict(records)
