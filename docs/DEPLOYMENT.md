# Running and deploying

## 0. On your own computer

**The website** needs [Node.js](https://nodejs.org) 22 or newer.

```bash
cd automl-agent/web
npm install
npm run dev
```

Open http://localhost:5173. The first start downloads 42 MB. Stop it with Ctrl+C.

**The command line** needs [Python](https://www.python.org) 3.12 or newer.

```bash
cd automl-agent
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac or Linux
pip install -e ".[boost]"
automl-agent datasets/titanic.csv --target survived --out my-model
```

## 1. The website on GitHub Pages (free)

1. Create an empty **public** repository on GitHub, for example `automl-agent`. Do not add a README there.
2. In a terminal, inside this folder:

   ```bash
   git init -b main
   git add .
   git commit -m "AutoML Agent"
   git remote add origin https://github.com/kopiladevkota/automl-agent.git
   git push -u origin main
   ```

3. On GitHub, open **Settings → Pages**. Under **Build and deployment**, set **Source** to **GitHub Actions**.
4. Open **Actions → Publish the website → Run workflow**. A few minutes later the site is at
   `https://kopiladevkota.github.io/automl-agent/`.

Every later push to `main` publishes again. The repository name does not matter, because all paths are relative.

| Problem | Fix |
|---|---|
| The push is refused because of a workflow file | Run `gh auth refresh -s workflow`, or give your token the `workflow` scope |
| The "deploy" step fails with 404 | Step 3 was skipped. Set the source, then run the workflow again |
| The page is blank | Pages is publishing the branch, not the workflow. Set the source to GitHub Actions |

## 2. The server on one machine

Needs Docker.

```bash
make env      # writes .env with random secrets
make up       # API on :8000 (documentation at /docs), interface on :8501
docker compose up -d --scale api=3 --scale worker=4
```

Back up `.env`. Without `ENCRYPTION_KEYS`, stored files cannot be read. To rotate, put a new key in front: `ENCRYPTION_KEYS=new,old`.

## 3. Kubernetes

`deploy/k8s/automl.yaml` runs the API with a CPU-based autoscaler and scales workers by queue length (this needs [KEDA](https://keda.sh)). Provide PostgreSQL, Redis and S3-compatible storage, then:

```bash
docker build -t ghcr.io/kopiladevkota/automl-agent:latest . && docker push ghcr.io/kopiladevkota/automl-agent:latest
kubectl create secret generic automl --from-env-file=production.env
kubectl apply -f deploy/k8s/automl.yaml
```

Put HTTPS in front of the API before anyone uses it over the internet.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URLS` | SQLite file | One writer per shard, separated by commas |
| `DATABASE_REPLICA_URLS` | none | Read replicas: `a1\|a2,b1` gives two for shard 0 and one for shard 1 |
| `REDIS_URL` | localhost | Queue, progress and limits |
| `STORAGE_URL` | `./storage` | A folder, or `s3://bucket/prefix` (with `S3_ENDPOINT_URL` for other providers) |
| `SECRET_KEY`, `ENCRYPTION_KEYS` | required | Made by `make env` |
| `CORS_ORIGINS` | localhost:8501 | Websites that may call the API |
| `MAX_UPLOAD_MB` / `MAX_TRAINING_ROWS` | 1024 / 200000 | Size limits |
| `RETENTION_HOURS` | 72 | When data is deleted |
| `JOBS_PER_USER` / `PREDICTIONS_PER_MINUTE` | 3 / 600 | Fair use |
| `LLM_PROVIDER` | none | `groq`, `ollama`, `openai` or `anthropic`, with `LLM_MODEL` and the provider's key, such as `GROQ_API_KEY` |

A free language model: get a key from Groq, then set `LLM_PROVIDER=groq` and `GROQ_API_KEY`. The default model is `openai/gpt-oss-120b`, because Groq switched off Llama 3.3 70B for free accounts in August 2026.

Add shards only at a quiet time. About 1/n of users change shard, and their rows must be copied across first. No tool for that is included.
