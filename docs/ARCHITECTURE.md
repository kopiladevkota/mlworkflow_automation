# Architecture

## The main decision: one engine, two places to run

GitHub Pages serves files. It cannot run FastAPI, Celery or Redis. Rather than build a mock-up for the website, the engine was written as a dependency-light Python package that also runs in WebAssembly.

| | Browser edition | Server edition |
|---|---|---|
| Who computes | the visitor's computer | your machines |
| Cost of one more user | nothing | one more job in a queue |
| Privacy | data never leaves the tab | encrypted at rest, deleted after 72 hours |
| Best for | demos, teaching, private data | big files, teams, prediction endpoints |

## Engine (`src/automl_agent`)

```
data.py → profile.py → planner.py → codegen.py → search.py → evaluate.py → explain.py, trust.py → export.py
                              └────────────── session.py ties them together ──────────────┘
                                       agent.py puts a conversation in front
```

**Glass box by construction.** `planner.py` never changes the data it plans for. It produces a *recipe* (plain JSON) and a list of *decisions* (what, why, evidence). `codegen.py` turns the recipe into Python source, and `load_source()` executes it. There is no second implementation that could drift from the one shown. Names and values from the user's file are embedded with `repr()`, so they can only be string literals. A test tries to break out with hostile column names.

**Formulas typed in chat** go through an allow-list on the syntax tree (`expressions.py`). User text is never passed to `eval`.

## Browser edition (`web`)

1. The page shows recorded runs at once. They are real engine output, produced by `web/scripts/record.py`.
2. "Train it live" starts a Web Worker. It downloads Pyodide, NumPy, pandas, scikit-learn, LightGBM, XGBoost and Optuna (42 MB), checks them against pinned hashes at build time, and keeps them in browser storage.
3. The worker calls the same `Session` class as the server. Progress events reach the page as messages, so the page never freezes.

Python cannot be interrupted mid-fit, so **Stop** ends the worker, starts a new one and reloads the table.

## Server edition (`server`)

| Concern | How it is handled |
|---|---|
| **Horizontal scaling** | The API keeps no state. Any copy can serve any request, including the progress of a job started through another copy. Add copies freely. |
| **Background jobs** | Celery with late acknowledgement: if a worker dies, its job goes to another. Small and large files use separate queues, so one big job does not hold up small ones. |
| **Live progress** | Redis Streams, delivered as server-sent events. Reconnecting resumes from the last event. |
| **Sharding** | Each user lives on one database shard, picked by rendezvous hashing. Going from 3 to 4 shards moves about a quarter of users instead of nearly all. The user id is derived from the email, so no lookup table is needed. |
| **Separate reads and writes** | Lists go to replicas. Reads that must see a fresh write go to the writer. |
| **Caching** | The same file, settings, budget and engine version return the finished model without training again. Recent sessions stay in memory. |
| **Large files** | Uploads are streamed to disk, encrypted in 4 MB frames, then read in chunks with a one-pass uniform sample. Memory stays flat. |
| **Security** | Argon2 passwords, short-lived JWTs with refresh tokens, AES-256-GCM files with key rotation, hashed API keys, Redis token-bucket limits shared by all copies, an audit table. Another user's item looks exactly like a missing one. |
| **Automatic deletion** | A scheduled task removes files and rows after `RETENTION_HOURS`. |
| **Reliability** | Liveness and readiness checks, automatic retries with back-off, soft and hard time limits, cancellation. A language-model outage falls back to the built-in planner. |
| **Monitoring** | Prometheus metrics at `/metrics`, a request id on every response. |

### A training request

```mermaid
sequenceDiagram
  participant C as Client
  participant A as API (any copy)
  participant D as User's shard
  participant R as Redis
  participant W as Worker
  C->>A: POST /v1/jobs
  A->>D: same fingerprint finished before?
  A->>D: insert job (queued)
  A->>R: enqueue
  A-->>C: 202 with job id
  C->>A: GET /v1/jobs/{id}/events
  W->>R: take the job
  W->>R: publish stage, decision, race and tune events
  R-->>C: live progress, through any copy
  W->>D: report and status
```

## What was tested, and what was not

Tested here: two API copies, a Celery worker, Redis and two SQLite shards as real processes; S3 storage against a simulated S3; the site in Chrome; the Streamlit app against the live API.

**Not tested here:** the Docker images, the Kubernetes manifests, real PostgreSQL replicas, and a live language-model provider (the tool-calling loop was tested with a stand-in). The Compose file and manifests were checked for valid YAML only.
