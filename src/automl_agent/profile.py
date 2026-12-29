"""Descriptive and diagnostic intelligence: what is in the table and what is wrong with it."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .util import fmt, is_numeric, pct

NUMBER = re.compile(r"^\s*[-+(]?\s*[$€£¥₹]?\s*[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?\s*%?\s*\)?\s*$")
TARGET_HINTS = [
    "target",
    "label",
    "class",
    "outcome",
    "churn",
    "churned",
    "survived",
    "default",
    "fraud",
    "is_fraud",
    "price",
    "sales",
    "salary",
    "charges",
    "revenue",
    "species",
    "diagnosis",
    "response",
    "y",
    "subscribed",
    "converted",
    "income",
    "score",
    "quality",
    "total",
]


def to_number(series: pd.Series) -> pd.Series:
    """Turn '$1,200', '45%' and '(300)' into numbers."""
    text = series.astype("string").str.strip()
    negative = text.str.match(r"^\(.*\)$", na=False)
    text = text.str.replace(r"[$€£¥₹,%()\s]", "", regex=True)
    number = pd.to_numeric(text, errors="coerce").astype("float64")
    return number.where(~negative.to_numpy(dtype=bool), -number)


def role_of(series: pd.Series) -> str:
    """Classify a column: numeric, number_text, boolean, categorical, datetime, text, id or constant."""
    values = series.dropna()
    n, unique = len(values), values.nunique()
    if unique <= 1:
        return "constant"
    name = str(series.name).lower()
    id_name = bool(re.search(r"(^|[_\s])(id|uuid|guid|key|index)$|^id([_\s]|$)", name)) or bool(
        re.search(r"[a-z]I[dD]$", str(series.name))
    )
    if pd.api.types.is_bool_dtype(values):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(values):
        return "datetime"
    if is_numeric(values):
        if unique == n and (id_name or (pd.api.types.is_integer_dtype(values) and _is_counter(values))):
            return "id"
        return "numeric"
    sample = values.astype(str)
    if len(sample) > 2000:
        sample = sample.sample(2000, random_state=0)
    if sample.map(lambda v: bool(NUMBER.match(v))).mean() > 0.95:
        return "number_text"
    if _looks_like_date(sample):
        return "datetime"
    if unique / n > 0.9 and n > 30:
        return "text" if sample.str.split().str.len().mean() >= 4 else "id"
    if unique > 50 and sample.str.split().str.len().mean() >= 5:
        return "text"
    return "categorical"


def _is_counter(values: pd.Series) -> bool:
    steps = np.diff(np.sort(values.to_numpy()))
    return len(steps) > 0 and bool((steps == 1).mean() > 0.98)


def _looks_like_date(sample: pd.Series) -> bool:
    head = sample.head(200)
    if (
        not head.str.contains(
            r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}.*[A-Za-z]{3}|[A-Za-z]{3,9} \d{1,2},? \d{4}", regex=True
        ).mean()
        > 0.9
    ):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bool(pd.to_datetime(head, errors="coerce", format="mixed").notna().mean() > 0.9)


def profile(frame: pd.DataFrame, rows_total: int | None = None) -> dict:
    columns = [profile_column(frame[c]) for c in frame.columns]
    n = len(frame)
    duplicates = int(frame.duplicated().sum())
    cells = frame.size or 1
    missing = int(frame.isna().sum().sum())
    result = {
        "rows": n,
        "rows_total": rows_total or n,
        "n_columns": frame.shape[1],
        "columns": columns,
        "duplicates": duplicates,
        "missing_cells": missing,
        "missing_rate": missing / cells,
        "roles": pd.Series([c["role"] for c in columns]).value_counts().to_dict(),
        "association": association(frame, columns),
        "target_suggestions": suggest_targets(frame, columns),
    }
    result["quality_score"], result["issues"] = quality(result)
    return result


def profile_column(series: pd.Series) -> dict:
    role = role_of(series)
    values = series.dropna()
    info: dict = {
        "name": str(series.name),
        "role": role,
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "missing_rate": float(series.isna().mean()),
        "unique": int(values.nunique()),
        "examples": [str(v)[:60] for v in values.drop_duplicates().head(3)],
    }
    if role in {"numeric", "number_text"} or (role in {"id", "constant"} and is_numeric(series)):
        number = (values if is_numeric(series) else to_number(values).dropna()).astype("float64")
        if len(number):
            q1, median, q3 = number.quantile([0.25, 0.5, 0.75])
            spread = q3 - q1
            outside = (number < q1 - 1.5 * spread) | (number > q3 + 1.5 * spread)
            counts, edges = np.histogram(number, bins=min(24, max(2, number.nunique())))
            info |= {
                "mean": number.mean(),
                "std": number.std(),
                "min": number.min(),
                "q1": q1,
                "median": median,
                "q3": q3,
                "max": number.max(),
                "skew": number.skew() if len(number) > 2 else 0.0,
                "zeros": int((number == 0).sum()),
                "outliers": int(outside.sum()) if spread > 0 else 0,
                "histogram": {"counts": counts, "edges": edges},
            }
    elif role == "datetime":
        dates = pd.to_datetime(values, errors="coerce", format="mixed").dropna()
        if len(dates):
            info |= {"min": str(dates.min()), "max": str(dates.max())}
    if role in {"categorical", "boolean"} or (role == "numeric" and values.nunique() <= 10):
        top = values.astype(str).value_counts().head(12)
        info["top"] = [{"value": str(k)[:60], "count": int(v)} for k, v in top.items()]
    if role == "categorical":
        text = values.astype(str)
        info["variants"] = int(text.nunique() - text.str.strip().str.lower().nunique())
    return info


def association(frame: pd.DataFrame, columns: list[dict], limit: int = 14) -> dict:
    """One 0-1 strength per column pair, whatever their types.

    Pearson |r| for two numbers, the correlation ratio for a number and a
    category, and bias-corrected Cramér's V for two categories.
    """
    usable = [
        c["name"]
        for c in columns
        if c["role"] in {"numeric", "number_text", "categorical", "boolean"}
        and (c["role"] != "categorical" or c["unique"] <= 50)
    ][:limit]
    part = frame if len(frame) <= 5000 else frame.sample(5000, random_state=0)
    roles = {c["name"]: c["role"] for c in columns}
    data = {}
    for name in usable:
        if roles[name] == "number_text":
            data[name] = to_number(part[name])
        elif roles[name] == "numeric":
            data[name] = part[name].astype("float64")
        else:
            data[name] = part[name].astype("string")
    size = len(usable)
    matrix = np.eye(size)
    for i in range(size):
        for j in range(i + 1, size):
            matrix[i, j] = matrix[j, i] = pair_strength(data[usable[i]], data[usable[j]])
    return {"names": usable, "matrix": matrix}


def pair_strength(a: pd.Series, b: pd.Series) -> float:
    keep = a.notna() & b.notna()
    a, b = a[keep], b[keep]
    if len(a) < 10 or a.nunique() < 2 or b.nunique() < 2:
        return 0.0
    if is_numeric(a) and is_numeric(b):
        return float(abs(np.corrcoef(a.astype("float64"), b.astype("float64"))[0, 1]))
    if is_numeric(b):
        a, b = b, a
    if is_numeric(a):
        a = a.astype("float64")
        groups = a.groupby(b.astype(str))
        means, sizes = groups.mean(), groups.size()
        total = float(((a - a.mean()) ** 2).sum())
        between = float((sizes * (means - a.mean()) ** 2).sum())
        # Subtract what pure noise would explain, so many-valued categories are not flattered.
        k, n = len(sizes), len(a)
        ratio = between / total if total else 0.0
        return float(np.sqrt(max(0.0, 1 - (1 - ratio) * (n - 1) / max(1, n - k))))
    table = pd.crosstab(a.astype(str), b.astype(str)).to_numpy(dtype=float)
    n = table.sum()
    expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / n
    phi2 = float(((table - expected) ** 2 / expected).sum() / n)
    r, c = table.shape
    phi2 = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r2, c2 = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-9, min(r2, c2) - 1))) if min(r2, c2) > 1 else 0.0


def suggest_targets(frame: pd.DataFrame, columns: list[dict]) -> list[dict]:
    """Rank columns by how much they look like something a person would want to predict."""
    scored = []
    for position, column in enumerate(columns):
        if column["role"] in {"id", "constant", "text", "datetime"} or column["missing_rate"] > 0.5:
            continue
        name = column["name"].lower().strip()
        words = re.split(r"[^a-z]+", name)
        score, why = 0.0, []
        if name in TARGET_HINTS or name in {"is_" + h for h in TARGET_HINTS}:
            score += 3
            why.append("its name is a typical outcome")
        elif any(w in TARGET_HINTS and len(w) > 1 for w in words):
            score += 1.5
            why.append("its name suggests an outcome")
        if position == len(columns) - 1:
            score += 1.5
            why.append("it is the last column")
        if position == 0:
            score += 0.4
        if column["unique"] == 2:
            score += 0.6
            why.append("it has two outcomes")
        if column["role"] == "categorical" and column["unique"] > 20:
            score -= 3
        scored.append(
            {
                "name": column["name"],
                "score": score,
                "task": task_for(frame[column["name"]]),
                "why": ", ".join(why) or "it is usable as an outcome",
            }
        )
    return sorted(scored, key=lambda s: -s["score"])[:4]


def task_for(target: pd.Series) -> str:
    role = role_of(target)
    values = target.dropna()
    if role == "number_text":
        values = to_number(values).dropna()
        role = "numeric"
    if role == "numeric":
        whole = bool(np.allclose(values, np.round(values)))
        few = values.nunique() <= (15 if whole else 2)
        # A whole number repeated many times is a class code; a count over a small table is not.
        if few and len(values) / values.nunique() >= 10:
            return "classification"
        return "regression"
    return "classification"


def quality(result: dict) -> tuple[int, list[dict]]:
    """A 0-100 readiness score with the reasons for every point lost."""
    issues: list[dict] = []
    n = result["rows"]

    def add(level: str, title: str, detail: str, cost: float, column: str | None = None):
        issues.append({"level": level, "title": title, "detail": detail, "cost": cost, "column": column})

    if result["duplicates"]:
        rate = result["duplicates"] / n
        add(
            "warning",
            f"{result['duplicates']:,} duplicate rows",
            "Copies can land in both training and test data and inflate the score. They are removed before the split.",
            min(12, 60 * rate),
        )
    if n < 500:
        add("warning", f"Only {n:,} rows", "Scores will carry wide confidence intervals.", 8)
    for c in result["columns"]:
        name = c["name"]
        if c["role"] == "constant":
            add("info", f"{name} never changes", "It cannot help a model, so it is dropped.", 1, name)
        elif c["role"] == "id":
            add("info", f"{name} looks like an identifier", "A model would memorise it, so it is dropped.", 1, name)
        if c["missing_rate"] > 0.5:
            add(
                "warning",
                f"{name} is {pct(c['missing_rate'], 0)} empty",
                "Too little is known to fill it in reliably.",
                5,
                name,
            )
        elif c["missing_rate"] > 0.02:
            add(
                "warning",
                f"{name} is {pct(c['missing_rate'])} empty",
                "Filled in, with a flag marking which rows were filled.",
                min(4, 12 * c["missing_rate"]),
                name,
            )
        if c.get("variants"):
            add(
                "warning",
                f"{name} spells the same value in different ways",
                f"{c['variants']} spelling variants are merged.",
                2,
                name,
            )
        if c["role"] == "number_text":
            add(
                "warning",
                f"{name} holds numbers stored as text",
                f"For example {c['examples'][0]!r}. Converted to numbers.",
                2,
                name,
            )
        if abs(c.get("skew") or 0) > 3 and c["role"] == "numeric" and c["unique"] > 10:
            add(
                "info",
                f"{name} is heavily skewed",
                f"Skewness {fmt(c['skew'], 1)}, with {c['outliers']:,} outlying values.",
                1,
                name,
            )
    score = max(0, round(100 - sum(i["cost"] for i in issues)))
    order = {"critical": 0, "warning": 1, "info": 2}
    return score, sorted(issues, key=lambda i: (order[i["level"]], -i["cost"]))
