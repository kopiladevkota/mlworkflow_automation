<img src="web/public/logo.svg" width="72" alt="" />

# AutoML Agent

**AutoML that shows its work.** Load a table, ask questions in plain English, train and compare models, see the reason for every decision, and take the code with you.

Developed by **Kopila Devkota**

![The home page: every Titanic passenger the model had never seen, with a draggable decision line](docs/images/home.webp)

**[Watch the 100-second walkthrough](docs/walkthrough.mp4)** · [How it works](docs/ARCHITECTURE.md) · [Methods](docs/METHODS.md) · [Benchmark](docs/BENCHMARKS.md) · [Deployment](docs/DEPLOYMENT.md) · [Code tour](docs/CODE_TOUR.md)

## Why it exists

Most AutoML tools return a score and a black box. This one is built around four ideas:

1. **The code you see is the code that ran.** The agent writes its cleaning, feature and model steps as Python source, then executes that same source. A test reruns every exported script in a clean process and checks that it gives the reported score.
2. **It is allowed to say no.** Scores come from sealed rows, with a 95% interval. If the interval includes guessing, the verdict is "No usable signal found".
3. **It looks for ways to be fooled.** Columns that give the answer away, placeholder codes such as −1, duplicate rows and columns that dominate suspiciously are caught before training.
4. **One engine runs everywhere.** The same Python package runs in a browser tab through WebAssembly, on the command line, and behind a scalable API.

## Try it

| | |
|---|---|
| **In the browser** | `make web`, then open http://localhost:5173. The published site needs no server at all. |
| **On the command line** | `pip install -e ".[boost]"` then `automl-agent datasets/titanic.csv --target survived --out my-model` |
| **As a library** | see below |
| **As a server** | `make env && make up`, then open http://localhost:8501 |

```python
from automl_agent import Session

session = Session()
session.load("datasets/titanic.csv", "titanic.csv")
session.set_target("survived")
report = session.train("quick")
print(report["verdict"]["text"])
print(session.ask("why did you block alive?")["text"])
```

## Predicting new data

```bash
automl-agent old_customers.csv --target churned --predict new_customers.csv
```

This trains on the first file and writes `new_customers_predictions.csv`. On the site, use the **Predict** tab. In the exported zip, run `python predict.py new.csv out.csv`.

A fifth of each table was hidden from the system, which trained on the rest and then predicted the hidden rows:

| Table | Hidden rows | Right | Always guessing the most common answer |
|---|---|---|---|
| Titanic survival | 157 | 87.3% | 58.6% |
| Penguin species | 69 | 100% | 43.5% |
| Bank subscriptions | 1,000 | 86.5% (finds 84% of each outcome, on average) | 88.1% (finds no subscribers at all) |
| Synthetic churn (random numbers) | 100 | refused: "No usable signal found" | |

Accuracy depends on the data, not only on the tool.

## What it does

| Stage | What happens |
|---|---|
| **Profile** | Types, gaps, outliers, spelling variants, one association measure for numbers and categories, a quality score with reasons |
| **Clean** | Duplicates, money and percentages stored as text, dates, placeholder codes, long tails, missing-value flags |
| **Protect** | Leak detection, redundant columns, a sealed test set, optional split by time |
| **Engineer** | Ratios, products and differences, kept only if the whole model clearly improves. Your own formulas through chat |
| **Search** | 7 or 8 model families raced by successive halving, Optuna tuning, greedy blending |
| **Predict** | A whole file of new rows, one case in a form, or an API call. Each answer comes with its chance or range, and unsure rows are marked |
| **Explain** | Permutation importance, Shapley values, partial dependence, counterfactuals, all on the original columns |
| **Trust** | Conformal prediction, calibration, fairness by group, drift, missing-value stress test, learning curve |
| **Export** | One-file script, notebook, model, FastAPI service with Dockerfile, model card, JSON report |
| **Chat** | 26 tools behind plain questions. Works with no API key. Groq, Ollama or any OpenAI-compatible model is optional |

![The agent blocks a column that gives the answer away](docs/images/leak.webp)

## Results

Average rank over 9 small public tables and 3 splits each (lower is better): **FLAML 2.20, AutoML Agent 2.22**, random forest 2.78, version 1 of this project 2.80. So its accuracy is level with an established AutoML library, and the difference is transparency. Tables, protocol and limits are in [BENCHMARKS.md](docs/BENCHMARKS.md).

Measured on a 2-core machine:

| | |
|---|---|
| 1 GB CSV, 10 million rows | loaded and profiled in 19 s, under 400 MB of memory (trains on a 200,000-row sample) |
| 6 training jobs | 57 s with one worker, 31 s with two |
| Predictions, 10 rows per request | 34 requests/s with one API copy, 65 with two |
| Titanic, quick budget, inside a browser | about 20 s after the 42 MB engine has loaded |

## Architecture

```mermaid
flowchart LR
  subgraph Browser["In the browser (GitHub Pages)"]
    UI[React] --> W[Web Worker] --> PY[Python in WebAssembly] --> E1[automl_agent]
  end
  subgraph Server["On servers"]
    ST[Streamlit or any client] --> GW[Load balancer] --> API[FastAPI × N]
    API --> R[(Redis: queue, progress, limits)]
    R --> CW[Celery workers × N] --> E2[automl_agent]
    API --> DB[(PostgreSQL shards and replicas)]
    CW --> DB
    CW --> S3[(Encrypted files)]
    API --> S3
  end
```

## Put your own copy online

Push this folder to a GitHub repository, then choose **Settings → Pages → Source: GitHub Actions**. The included workflow builds and publishes the site. Steps and fixes for common problems are in [DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Tests

```bash
make install && make test                      # 85 Python tests, with real Redis, Celery and two API copies
cd web && npm ci && npm run build && npm test  # 5 browser tests, including training inside Chrome
```

## Honest limits

- It handles tables only: no images, no audio, no forecasting. Free-text columns get simple TF-IDF features.
- The built-in chat planner matches questions with rules. It covers the listed tools, not open conversation.
- Leak detection finds columns that predict the outcome almost perfectly. A subtle leak can still get through, so read the inputs.
- Explanations describe the model, never cause and effect.
- In the browser, about 100 MB is a sensible upper limit for a file. The server streams up to 1 GB.

## Licence and credit

MIT © 2026 Kopila Devkota. You may use and change this, as long as the copyright notice stays. To cite it, see [CITATION.cff](CITATION.cff).

Sample data: Titanic and Palmer penguins from [seaborn-data](https://github.com/mwaskom/seaborn-data); Bank Marketing by S. Moro, P. Rita and P. Cortez, [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing), CC BY 4.0. Churn, fraud and shop sales are synthetic.
