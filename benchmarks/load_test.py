"""Throughput of the prediction endpoint and of the job queue as copies are added. Starts real processes.

    python benchmarks/load_test.py
"""

import asyncio
import base64
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

DATA = Path(__file__).parent.parent / "datasets/titanic.csv"
ROW = {"pclass": 3, "sex": "male", "age": 30, "fare": 8, "embarked": "S", "who": "man", "adult_male": True}


def start(env, api_copies, workers):
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    processes = [subprocess.Popen(["redis-server", "--port", "6399", "--save", ""], **quiet)]
    processes += [subprocess.Popen([sys.executable, "-m", "uvicorn", "automl_server.main:app", "--port", str(8100 + i), "--log-level", "error"], env=env, **quiet) for i in range(api_copies)]
    processes += [subprocess.Popen([sys.executable, "-m", "celery", "-A", "automl_server.queue", "worker", "-Q", "small,large", "-c", "1", "-n", f"w{i}", "-l", "error"], env=env, **quiet) for i in range(workers)]
    for i in range(api_copies):
        for _ in range(200):
            try:
                if httpx.get(f"http://127.0.0.1:{8100 + i}/health/ready").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.1)
    return processes


async def hammer(copies, key, seconds=8, clients=16):
    times, stop = [], time.perf_counter() + seconds
    async with httpx.AsyncClient(timeout=30) as client:
        async def one(i):
            while time.perf_counter() < stop:
                t = time.perf_counter()
                reply = await client.post(f"http://127.0.0.1:{8100 + i % copies}/v1/predict", headers={"X-API-Key": key}, json=[ROW] * 10)
                if reply.status_code == 200:
                    times.append(time.perf_counter() - t)
        await asyncio.gather(*(one(i) for i in range(clients)))
    times.sort()
    return len(times) / seconds, 1000 * times[len(times) // 2], 1000 * times[int(len(times) * 0.95)]


def main():
    import automl_server.main as server  # noqa: F401 - checks that the package is installed

    with tempfile.TemporaryDirectory() as folder:
        for copies in (1, 2):
            env = {**os.environ, "DATABASE_URLS": f"sqlite:///{folder}/{copies}.db", "REDIS_URL": "redis://127.0.0.1:6399/0", "SECRET_KEY": "k" * 40,
                   "ENCRYPTION_KEYS": base64.urlsafe_b64encode(os.urandom(32)).decode(), "STORAGE_URL": f"{folder}/{copies}", "JOBS_PER_USER": "20", "PREDICTIONS_PER_MINUTE": "1000000",
                   "OMP_NUM_THREADS": "1", "LOKY_MAX_CPU_COUNT": "1"}
            processes = start(env, copies, copies)
            try:
                url = "http://127.0.0.1:8100"
                token = httpx.post(url + "/v1/auth/register", json={"email": "load@example.com", "password": "correct horse battery"}).json()["access_token"]
                head = {"Authorization": f"Bearer {token}"}
                dataset = httpx.post(url + "/v1/datasets", headers=head, files={"file": ("t.csv", DATA.read_bytes())}, timeout=60).json()["id"]
                began = time.perf_counter()
                jobs = [httpx.post(url + "/v1/jobs", headers=head, json={"dataset_id": dataset, "target": "survived", "drop": [c]}).json()["id"] for c in ("age", "fare", "deck", "who", "alone", "sibsp")]
                while any(httpx.get(f"{url}/v1/jobs/{j}", headers=head).json()["status"] in {"queued", "running"} for j in jobs):
                    time.sleep(0.3)
                took = time.perf_counter() - began
                key = httpx.post(f"{url}/v1/jobs/{jobs[0]}/deploy", headers=head).json()["api_key"]
                rate, middle, slow = asyncio.run(hammer(copies, key))
                print(f"{copies} API, {copies} worker: {len(jobs)} trainings in {took:.0f} s; {rate:.0f} requests/s of 10 rows, median {middle:.0f} ms, p95 {slow:.0f} ms", flush=True)
            finally:
                for process in processes:
                    process.terminate()
                for process in processes:
                    process.wait()


if __name__ == "__main__":
    os.environ.setdefault("SECRET_KEY", "x" * 40)
    os.environ.setdefault("ENCRYPTION_KEYS", base64.urlsafe_b64encode(os.urandom(32)).decode())
    main()
