"""End to end against real processes: Redis, a Celery worker and two API replicas over two database shards."""

import base64
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import zipfile

import httpx
import pytest
from conftest import DATA

pytestmark = pytest.mark.slow


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    if not (shutil.which("redis-server") or os.getenv("TEST_REDIS_URL")):
        pytest.skip("redis-server is not installed")
    folder, processes = tmp_path_factory.mktemp("stack"), []
    redis_url = os.getenv("TEST_REDIS_URL")
    if not redis_url:
        port = free_port()
        redis_url = f"redis://127.0.0.1:{port}/0"
        processes.append(
            subprocess.Popen(
                ["redis-server", "--port", str(port), "--save", "", "--dir", str(folder)], stdout=subprocess.DEVNULL
            )
        )
    env = {
        **os.environ,
        "REDIS_URL": redis_url,
        "DATABASE_URLS": f"sqlite:///{folder}/a.db,sqlite:///{folder}/b.db",
        "SECRET_KEY": "k" * 40,
        "ENCRYPTION_KEYS": base64.urlsafe_b64encode(os.urandom(32)).decode(),
        "STORAGE_URL": str(folder / "files"),
        "MAX_UPLOAD_MB": "20",
        "LLM_PROVIDER": "",
    }
    log = open(folder / "log.txt", "w")  # noqa: SIM115
    worker = [
        sys.executable,
        "-m",
        "celery",
        "-A",
        "automl_server.queue",
        "worker",
        "-Q",
        "small,large",
        "-c",
        "1",
        "-l",
        "warning",
    ]
    processes.append(subprocess.Popen(worker, env=env, stdout=log, stderr=log))
    urls = []
    for _ in range(2):
        port = free_port()
        urls.append(f"http://127.0.0.1:{port}")
        processes.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "automl_server.main:app",
                    "--port",
                    str(port),
                    "--log-level",
                    "warning",
                ],
                env=env,
                stdout=log,
                stderr=log,
            )
        )
        for _ in range(100):
            try:
                if httpx.get(urls[-1] + "/health/ready").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError((folder / "log.txt").read_text())
    yield {"urls": urls, "folder": folder, "env": env}
    for process in reversed(processes):
        process.send_signal(signal.SIGTERM)
    for process in processes:
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            process.kill()


@pytest.fixture(scope="module")
def user(stack):
    return sign_up(stack["urls"][0], "one@example.com")


def sign_up(url, email):
    reply = httpx.post(url + "/v1/auth/register", json={"email": email, "password": "correct horse battery"})
    assert reply.status_code == 201, reply.text
    return {"Authorization": f"Bearer {reply.json()['access_token']}"}


@pytest.fixture(scope="module")
def trained(stack, user):
    one, two = stack["urls"]
    data = (DATA / "titanic.csv").read_bytes()
    dataset = httpx.post(one + "/v1/datasets", headers=user, files={"file": ("titanic.csv", data)}, timeout=30).json()
    job = httpx.post(one + "/v1/jobs", headers=user, json={"dataset_id": dataset["id"], "target": "survived"}).json()
    events = []
    # Started on one replica, followed on the other.
    with httpx.stream("GET", f"{two}/v1/jobs/{job['id']}/events", headers=user, timeout=180) as stream:
        for line in stream.iter_lines():
            if line.startswith("event: "):
                events.append(line[7:])
    return {"dataset": dataset, "job": job, "events": events}


def test_training_runs_in_the_background(stack, user, trained):
    assert trained["job"]["status"] == "queued"
    assert {"stage", "decision", "race", "tune", "done"} <= set(trained["events"]) and trained["events"][-1] == "end"
    job = httpx.get(f"{stack['urls'][0]}/v1/jobs/{trained['job']['id']}", headers=user).json()
    assert job["status"] == "done" and job["report"]["blocked"] == ["alive"]


def test_same_request_is_answered_from_the_cache(stack, user, trained):
    body = {"dataset_id": trained["dataset"]["id"], "target": "survived"}
    again = httpx.post(stack["urls"][1] + "/v1/jobs", headers=user, json=body).json()
    assert again["cached"] and again["id"] == trained["job"]["id"]


def test_chat_with_data_and_model(stack, user, trained):
    url = f"{stack['urls'][1]}/v1/datasets/{trained['dataset']['id']}/chat"
    assert "32.204" in httpx.post(url, headers=user, json={"text": "average fare"}, timeout=30).json()["text"]
    reply = httpx.post(
        url, headers=user, json={"text": "which columns matter most", "job_id": trained["job"]["id"]}, timeout=30
    ).json()
    assert reply["blocks"][0]["type"] == "bars"
    # A setting changed through one replica is seen by the other.
    httpx.post(url, headers=user, json={"text": "drop age"}, timeout=30)
    seen = httpx.get(f"{stack['urls'][0]}/v1/datasets/{trained['dataset']['id']}", headers=user).json()
    assert seen["settings"]["drop"] == ["age"]


def test_deploy_predict_and_revoke(stack, user, trained):
    url, job = stack["urls"][0], trained["job"]["id"]
    key = httpx.post(f"{url}/v1/jobs/{job}/deploy", headers=user).json()["api_key"]
    row = {"pclass": 1, "sex": "female", "age": 29, "fare": 100, "embarked": "S", "who": "woman", "adult_male": False}
    for replica in stack["urls"]:
        reply = httpx.post(replica + "/v1/predict", headers={"X-API-Key": key}, json=[row], timeout=30)
        assert reply.json()["predictions"][0]["prediction"] == "1"
    assert httpx.post(url + "/v1/predict", headers={"X-API-Key": key[:-1] + "x"}, json=[row]).status_code == 401
    httpx.delete(f"{url}/v1/jobs/{job}/deploy", headers=user)
    assert httpx.post(url + "/v1/predict", headers={"X-API-Key": key}, json=[row]).status_code == 401


def test_predict_a_file(stack, user, trained):
    files = {"file": ("new.csv", (DATA / "titanic.csv").read_bytes())}
    reply = httpx.post(
        f"{stack['urls'][1]}/v1/jobs/{trained['job']['id']}/predict", headers=user, files=files, timeout=60
    ).json()
    assert reply["rows"] == 891 and reply["check"]["accuracy"] > 0.75 and "predicted_survived" in reply["csv"]


def test_export_zip(stack, user, trained):
    reply = httpx.get(f"{stack['urls'][0]}/v1/jobs/{trained['job']['id']}/export", headers=user)
    assert {"train.py", "MODEL_CARD.md", "service/app.py"} <= set(zipfile.ZipFile(io.BytesIO(reply.content)).namelist())


def test_users_cannot_see_each_other(stack, trained):
    url, other = stack["urls"][0], sign_up(stack["urls"][0], "two@example.com")
    for path in (
        f"/v1/datasets/{trained['dataset']['id']}",
        f"/v1/jobs/{trained['job']['id']}",
        f"/v1/jobs/{trained['job']['id']}/export",
    ):
        assert httpx.get(url + path, headers=other).status_code == 404
    assert httpx.get(url + "/v1/datasets", headers=other).json() == []
    assert httpx.get(url + "/v1/datasets").status_code == 401


def test_files_are_encrypted_at_rest(stack, trained):
    stored = [p for p in (stack["folder"] / "files").rglob("*") if p.is_file()]
    assert len(stored) == 3 and not any(b"Southampton" in p.read_bytes() or p.read_bytes()[:2] == b"PK" for p in stored)


def test_cancel(stack, user):
    url = stack["urls"][0]
    dataset = httpx.post(
        url + "/v1/datasets",
        headers=user,
        files={"file": ("bank.csv", (DATA / "bank_marketing_5000.csv").read_bytes())},
        timeout=60,
    ).json()
    job = httpx.post(
        url + "/v1/jobs", headers=user, json={"dataset_id": dataset["id"], "target": "y", "budget": "thorough"}
    ).json()
    time.sleep(4)
    httpx.delete(f"{url}/v1/jobs/{job['id']}", headers=user)
    for _ in range(60):
        status = httpx.get(f"{url}/v1/jobs/{job['id']}", headers=user).json()["status"]
        if status == "cancelled":
            break
        time.sleep(1)
    assert status == "cancelled"


def test_bad_input(stack, user):
    url = stack["urls"][0]
    assert httpx.post(url + "/v1/datasets", headers=user, files={"file": ("x.csv", b"a\n1\n")}).status_code == 422
    assert (
        httpx.post(
            url + "/v1/datasets", headers=user, files={"file": ("x.csv", b"a,b\n" + b"1,2\n" * 6_000_000)}, timeout=60
        ).status_code
        == 413
    )
    assert (
        httpx.post(
            url + "/v1/auth/register", json={"email": "one@example.com", "password": "correct horse battery"}
        ).status_code
        == 409
    )
    assert (
        httpx.post(url + "/v1/auth/token", data={"username": "one@example.com", "password": "wrong"}).status_code == 401
    )


def test_expired_data_is_purged(stack, user, trained):
    code = (
        "import datetime; from sqlalchemy import update; from sqlalchemy.orm import Session; from automl_server.db import Dataset, get_shards; from automl_server.tasks import purge; s = get_shards()\n"
        "for e in s.writers:\n    with Session(e) as db:\n        db.execute(update(Dataset).values(expires_at=datetime.datetime(2020, 1, 1))); db.commit()\nprint(purge())"
    )
    run = subprocess.run([sys.executable, "-c", code], env=stack["env"], capture_output=True, text=True)
    assert run.returncode == 0 and int(run.stdout) >= 2, run.stderr
    assert not [p for p in (stack["folder"] / "files").rglob("*") if p.is_file()]
    assert httpx.get(stack["urls"][0] + "/v1/datasets", headers=user).json() == []


def test_rate_limit(stack):
    codes = [
        httpx.post(
            stack["urls"][i % 2] + "/v1/auth/token", data={"username": "x@example.com", "password": "nope"}
        ).status_code
        for i in range(14)
    ]
    assert 429 in codes, json.dumps(codes)
