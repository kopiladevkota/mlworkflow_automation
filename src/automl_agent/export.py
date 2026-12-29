"""Everything needed to leave this tool: a script, a notebook, a service and a model card."""

from __future__ import annotations

import io
import json
import platform
import re
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np

from . import __version__
from .codegen import MODELS, header, model_source, prepare_source, preprocessor_source
from .util import fmt, is_numeric, pct


def requirements(session) -> list[str]:
    names = ["numpy", "pandas", "scikit-learn", "joblib"]
    keys = {MODELS[m["key"]][0].split(".")[0] for m in session.result["model"]["members"]}
    names += sorted(keys & {"xgboost", "lightgbm"})
    if not session.load_report["delimiter"]:
        names.append("openpyxl")
    pins = []
    for name in names:
        try:
            pins.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            pins.append(name)
    return pins


def train_script(session) -> str:
    """A single file with no dependency on this project. It rebuilds and re-scores the model."""
    r, recipe, load = session.result, session.recipe, session.load_report
    info = session.info
    title = (
        f"Predict {r['target']} with {r['model']['label']}.\n\nWritten by AutoML Agent {__version__}, developed by Kopila Devkota.\n"
        f"Usage: python train.py {load['name']}\n\n"
        f"Expected test score ({r['evaluation']['metric']}): {r['evaluation']['score']:.6f}\n"
    )
    if load["sampled"]:
        title += f"Note: the model was trained on a random {load['rows_used']:,} of {load['rows_total']:,} rows, so a rerun on the full file differs.\n"
    members = r["model"]["members"]
    parts = [
        header(title).replace("import numpy as np\n", "import sys\n\nimport joblib\nimport numpy as np\n"),
        "# 1. CLEAN: turn the raw table into model inputs\n" + prepare_source(recipe),
        "",
        "# 2. LEARNED PREPROCESSING: fitted on training rows only\n" + preprocessor_source(recipe),
        "",
        "# 3. MODEL: the winner of the search, with its tuned settings\n"
        + model_source({"members": members}, info["task"], info["log_target"]),
        "",
        "# 4. LOAD, SPLIT, FIT AND SCORE\n" + _main_source(session),
    ]
    return _tidy_imports("\n".join(parts))


def _tidy_imports(source: str) -> str:
    """Move the scattered import lines to the top of the file."""
    close = source.index('"""', 3) + 3
    doc, rest = source[:close], source[close:].splitlines()
    found = {line for line in rest if re.match(r"(from|import) \w", line)}
    body = [line for line in rest if line not in found]
    plain = sorted(line for line in found if line == "import sys")
    third = sorted(line for line in found if line.startswith("import ") and line != "import sys")
    froms = sorted(line for line in found if line.startswith("from "))
    text = doc + "\n" + "\n".join(plain) + "\n\n" + "\n".join(third + froms) + "\n" + "\n".join(body)
    return re.sub(r"\n{4,}", "\n\n\n", text).strip() + "\n"


def _main_source(session) -> str:
    load, info, task = session.load_report, session.info, session.info["task"]
    lines = ["", "def load(path):", '    """Read the file and drop rows that cannot be used."""']
    if load["delimiter"]:
        lines += [
            "    try:",
            f"        df = pd.read_csv(path, sep={load['delimiter']!r}, encoding='utf-8-sig', low_memory=False, on_bad_lines='skip')",
            "    except UnicodeDecodeError:",
            f"        df = pd.read_csv(path, sep={load['delimiter']!r}, encoding='latin-1', low_memory=False, on_bad_lines='skip')",
        ]
    else:
        lines.append("    df = pd.read_excel(path)")
    lines += ["    df.columns = [str(c).strip() for c in df.columns]"]
    raw = list(session.frame.columns)
    lines += [f"    df = df[{raw!r}]", "    return df.drop_duplicates().dropna(subset=[TARGET])", "", ""]
    if task == "regression":
        numeric = session.frame[info["target"]].dtype.kind in "iuf"
        lines += [
            "def outcome(df):",
            "    values = " + ("df[TARGET].astype('float64')" if numeric else "to_number(df[TARGET])"),
            "    return values.dropna()",
            "",
        ]
        if not numeric and "def to_number" not in prepare_source(session.recipe):
            from .codegen import HELPERS

            lines = [HELPERS] + lines
    else:
        whole = session.frame[info["target"]].dtype.kind == "f"
        lines += [
            f"CLASSES = {info['classes']!r}",
            "",
            "",
            "def outcome(df):",
            "    labels = "
            + ("df[TARGET].astype('int64').astype(str)" if whole else "df[TARGET].astype(str).str.strip()"),
            "    return labels[labels.isin(CLASSES)].map({name: code for code, name in enumerate(CLASSES)}).astype(int)",
            "",
        ]
    lines += [
        "",
        "def main(path):",
        "    df = load(path)",
        "    y = outcome(df)",
        "    df = df.loc[y.index].reset_index(drop=True)",
        "    y = y.to_numpy()",
    ]
    if session.settings.time_column:
        lines += [
            f"    when = pd.to_datetime(df[{session.settings.time_column!r}], errors='coerce', format='mixed')",
            "    order = np.argsort(when.to_numpy(), kind='stable')",
            f"    cut = int(len(df) * (1 - {session.test_share}))",
            "    train, test = order[:cut], order[cut:]",
        ]
    else:
        lines += [
            "    train, test = train_test_split(",
            f"        np.arange(len(df)), test_size={session.test_share}, random_state=SEED"
            + (")" if task == "regression" else ", stratify=y)"),
        ]
    lines += [
        "    model = make_pipeline(make_preprocessor(), make_model())",
        "    model.fit(prepare(df.iloc[train]), y[train])",
    ]
    if task == "regression":
        lines += ["    prediction = model.predict(prepare(df.iloc[test]))", "    score = r2_score(y[test], prediction)"]
        metric = "r2_score"
    elif task == "binary":
        lines += [
            "    probability = model.predict_proba(prepare(df.iloc[test]))[:, 1]",
            "    score = roc_auc_score(y[test], probability)",
        ]
        metric = "roc_auc_score"
    else:
        lines += [
            "    probability = model.predict_proba(prepare(df.iloc[test]))",
            "    score = roc_auc_score(y[test], probability, multi_class='ovr', average='macro')",
        ]
        metric = "roc_auc_score"
    lines += [
        "    print(f'Test score: {score:.6f}')",
        "    joblib.dump(model, 'model.joblib')",
        "    return score",
        "",
        "",
        "if __name__ == '__main__':",
        f"    main(sys.argv[1] if len(sys.argv) > 1 else {load['name']!r})",
    ]
    imports = [f"from sklearn.metrics import {metric}"]
    if not session.settings.time_column:
        imports.append("from sklearn.model_selection import train_test_split")
    return "\n".join(imports + lines) + "\n"


def notebook(session) -> str:
    script = train_script(session)
    doc_end = script.index('"""', 3) + 3
    doc, code = script[3 : doc_end - 3], script[doc_end:]
    chunks = re.split(r"^# (\d\. .+)$", code, flags=re.M)
    r = session.result
    cells = [
        _cell(
            "markdown",
            f"# Predicting {r['target']}\n\n{r['verdict']['title']}. {r['verdict']['text']}\n\n{doc.split('Usage:')[0].strip()}",
        ),
        _cell("code", chunks[0].strip()),
    ]
    notes = {
        "1": "\n".join(
            f"- **{d['title']}.** {d['reason']}" for d in r["decisions"] if d["stage"] in {"clean", "features", "trust"}
        ),
        "3": "\n".join(f"- **{d['title']}.** {d['reason']}" for d in r["decisions"] if d["stage"] == "models"),
    }
    for title, body in zip(chunks[1::2], chunks[2::2], strict=True):
        cells.append(_cell("markdown", f"## {title}\n\n{notes.get(title[0], '')}".strip()))
        cells.append(_cell("code", body.split("if __name__")[0].strip()))
    cells.append(_cell("code", f"score = main({session.load_report['name']!r})"))
    return json.dumps(
        {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        indent=1,
    )


_cells = 0


def _cell(kind: str, text: str) -> dict:
    global _cells
    _cells += 1
    cell: dict = {"cell_type": kind, "id": f"cell-{_cells}", "metadata": {}, "source": text.splitlines(keepends=True)}
    return cell | ({"execution_count": None, "outputs": []} if kind == "code" else {})


def service_source(session) -> str:
    info, q = session.info, session.conformal["quantile"]
    task = info["task"]
    if task == "regression":
        body = f"    values = model.predict(prepare(df))\n    return [{{'prediction': float(v), 'low': float(v - {q!r}), 'high': float(v + {q!r})}} for v in values]"
    elif task == "binary":
        body = f"    values = model.predict_proba(prepare(df))[:, 1]\n    return [{{'prediction': CLASSES[int(v >= {session.threshold!r})], 'probability': float(v)}} for v in values]"
    else:
        body = "    values = model.predict_proba(prepare(df))\n    return [{'prediction': CLASSES[int(v.argmax())], 'probabilities': dict(zip(CLASSES, map(float, v)))} for v in values]"
    fields = []
    for column in session.recipe["inputs"]:
        kind = session.train_rows[column].dtype.kind
        fields.append((column, "float" if kind in "iuf" else "bool" if kind == "b" else "str"))
    return f'''"""Prediction service for {info["target"]}. Start with: uvicorn app:app"""

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pipeline import prepare

CLASSES = {info["classes"]!r}
INPUTS = {dict(fields)!r}

model = joblib.load("model.joblib")
app = FastAPI(title={"Predict " + info["target"]!r})


@app.get("/health")
def health():
    return {{"status": "ok"}}


@app.get("/schema")
def schema():
    return INPUTS


@app.post("/predict")
def predict(records: list[dict]):
    """Send a JSON list of rows. Columns left out are treated as missing."""
    if not 0 < len(records) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 rows.")
    df = pd.DataFrame(records).reindex(columns=list(INPUTS))
    for column, kind in INPUTS.items():
        if kind == "float":
            try:
                df[column] = pd.to_numeric(df[column]).astype("float64")
            except (TypeError, ValueError):
                raise HTTPException(422, f"{{column}} must be a number.") from None
{body}
'''


def predict_script(session) -> str:
    """Scores a CSV of new rows with the exported model. Depends only on the files next to it."""
    info, q, target = session.info, session.conformal["quantile"], session.info["target"]
    sep = session.load_report["delimiter"] or ","
    if info["task"] == "regression":
        body = f"""    value = model.predict(prepare(rows))
    df[{"predicted_" + target!r}] = value
    df["low"], df["high"] = value - {q!r}, value + {q!r}
"""
    else:
        pick = (
            f"(chance[:, 1] >= {session.threshold!r}).astype(int)"
            if session.threshold is not None
            else "chance.argmax(axis=1)"
        )
        body = f"""    chance = model.predict_proba(prepare(rows))
    df[{"predicted_" + target!r}] = [CLASSES[i] for i in {pick}]
    for i, name in enumerate(CLASSES):
        df[f"chance_of_{{name}}"] = chance[:, i].round(4)
"""
    return f'''"""Predict new rows.

Usage: python predict.py new_rows.csv predictions.csv

The input needs the columns listed in INPUTS. It does not need the outcome.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "service"))
from pipeline import prepare  # noqa: E402

INPUTS = {session.recipe["inputs"]!r}
NUMBERS = {[c for c in session.recipe["inputs"] if is_numeric(session.train_rows[c])]!r}
CLASSES = {info["classes"]!r}


def main(source, target):
    model = joblib.load(HERE / "service" / "model.joblib")  # only load model files that you trust
    df = pd.read_csv(source, sep={sep!r})
    rows = df.reindex(columns=INPUTS)
    rows[NUMBERS] = rows[NUMBERS].apply(pd.to_numeric, errors="coerce").astype("float64")
{body}    df.to_csv(target, index=False)
    print(f"Predicted {{len(df)}} rows. Saved to {{target}}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py new_rows.csv predictions.csv")
    main(sys.argv[1], sys.argv[2])
'''


def model_card(session) -> str:
    r = session.result
    e, c = r["evaluation"], r["conformal"]
    lines = [
        f"# Model card: predicting {r['target']}",
        "",
        f"**{r['verdict']['title']}.** {r['verdict']['text']}",
        "",
        "## Model",
        "",
        f"- Type: {r['model']['label']}",
        f"- Data: {session.load_report['name']}, {r['rows']['train']:,} training rows and {r['rows']['test']:,} test rows",
        f"- Inputs: {', '.join(r['inputs'])}",
        f"- Cross-validation: {fmt(r['model']['cv'])} ± {fmt(r['model']['cv_std'])}",
        "",
        "## Test results",
        "",
        "| Measure | Model | Baseline |",
        "|---|---|---|",
    ]
    lines += [
        f"| {k} | {fmt(v)} | {fmt(e['baseline'][k]) if k in e['baseline'] else ''} |" for k, v in e["metrics"].items()
    ]
    lines += [
        "",
        f"Baseline: {e['baseline']['name'].lower()}.",
        "",
        "## Uncertainty",
        "",
        f"Prediction {'ranges' if r['task'] == 'regression' else 'sets'} are calibrated for {pct(c['level'], 0)} coverage. On the test rows they covered {pct(c['coverage'])}.",
        "",
        "## What it relies on",
        "",
    ]
    lines += [
        f"- {i['column']}: the score falls by {fmt(i['importance'])} when it is shuffled" for i in r["importance"][:6]
    ]
    lines += ["", "## Decisions", ""] + [f"- **{d['title']}.** {d['reason']}" for d in r["decisions"]]
    lines += [
        "",
        "## Limits",
        "",
        "- Scores describe data like the training table. Check for drift before using the model on anything newer.",
        "- Importance and Shapley values describe the model, not cause and effect.",
        "- Not reviewed for medical, legal, hiring or credit decisions.",
        "",
        "## Next steps",
        "",
    ] + [f"- {s}" for s in r["next_steps"]]
    return "\n".join(lines) + f"\n\n---\nMade with AutoML Agent {__version__}. Developed by Kopila Devkota.\n"


def build_files(session) -> dict[str, bytes]:
    r = session.result
    buffer = io.BytesIO()
    joblib.dump(session.pipeline, buffer, compress=3)
    pins = requirements(session)
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    readme = (
        f"# {r['target']} model\n\n- `train.py`: rebuilds the model from {session.load_report['name']} and prints its test score\n"
        "- `predict.py`: predicts a CSV of new rows with the finished model\n- `notebook.ipynb`: the same steps with the reason for each\n- `MODEL_CARD.md`: results, limits and decisions\n"
        "- `service/`: a FastAPI prediction service\n- `report.json`: every number behind the app's charts\n\n"
        "```bash\npip install -r requirements.txt\npython train.py " + session.load_report["name"] + "\n\n"
        "cd service && docker build -t predictor . && docker run -p 8000:8000 predictor\n```\n\n"
        "Only load `model.joblib` files that you trust: unpickling can run code.\n"
    )
    files: dict[str, str | bytes] = {
        "README.md": readme,
        "train.py": train_script(session),
        "notebook.ipynb": notebook(session),
        "MODEL_CARD.md": model_card(session),
        "requirements.txt": "\n".join(pins) + "\n",
        "report.json": json.dumps({k: v for k, v in r.items() if k != "code"}, indent=1),
        "predict.py": predict_script(session),
        "example_new_rows.csv": session.example_file(),
        "service/app.py": service_source(session),
        "service/pipeline.py": '"""Cleaning, features and model, as run by AutoML Agent."""\n' + r["code"],
        "service/model.joblib": buffer.getvalue(),
        "service/requirements.txt": "\n".join([*pins, "fastapi", "uvicorn[standard]"]) + "\n",
        "service/Dockerfile": (
            f"FROM python:{python}-slim\nWORKDIR /app\nRUN useradd --create-home runner\nCOPY requirements.txt .\n"
            "RUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nUSER runner\nEXPOSE 8000\n"
            'CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]\n'
        ),
    }
    return {name: text if isinstance(text, bytes) else text.encode() for name, text in files.items()}


def verify(session) -> dict:
    """Run the exported train.py on the original file and compare its score with the reported one."""
    from .util import AgentError

    if session.source is None:
        raise AgentError("The original file is not in memory, so the script cannot be rerun here.")
    script = train_script(session)
    if session.load_report["sampled"]:
        raise AgentError("The table was sampled, so rerunning on the whole file would give a slightly different score.")
    namespace: dict = {"__name__": "exported"}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(session.load_report["name"]).name
        path.write_bytes(session.source)
        script = script.replace("joblib.dump(model, 'model.joblib')", "pass")
        exec(compile(script, "train.py", "exec"), namespace)  # noqa: S102 - our own generated script
        again = float(namespace["main"](str(path)))
    reported = session.result["evaluation"]["score"]
    return {
        "reported": reported,
        "rerun": again,
        "difference": abs(again - reported),
        "match": bool(np.isclose(again, reported, atol=1e-6)),
        "platform": platform.platform(),
    }
