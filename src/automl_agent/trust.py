"""Checks most AutoML tools skip: honest uncertainty, fairness, stability and drift."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, roc_auc_score

from .search import score
from .util import SEED, AgentError, is_numeric


def conformal_fit(task: str, y: np.ndarray, oof: np.ndarray, level: float = 0.9) -> dict:
    """Calibrate prediction sets from out-of-fold errors (cross-conformal, Vovk 2015)."""
    if task == "regression":
        errors = np.abs(y - oof)
    else:
        errors = 1 - oof[np.arange(len(y)), y]
    errors = errors[np.isfinite(errors)]
    rank = min(1.0, np.ceil((len(errors) + 1) * level) / len(errors))
    return {"level": level, "quantile": float(np.quantile(errors, rank, method="higher"))}


def conformal_check(task: str, y: np.ndarray, prediction: np.ndarray, fit: dict) -> dict:
    """Does the promised coverage hold on test rows the calibration never saw?"""
    q = fit["quantile"]
    if task == "regression":
        return {**fit, "coverage": float((np.abs(y - prediction) <= q).mean()), "width": 2 * q}
    sets = prediction >= 1 - q
    sizes = sets.sum(axis=1)
    return {
        **fit,
        "coverage": float(sets[np.arange(len(y)), y].mean()),
        "certain": float((sizes == 1).mean()),
        "unsure": float((sizes > 1).mean()),
        "none": float((sizes == 0).mean()),
        "average_size": float(sizes.mean()),
    }


def fairness(
    rows: pd.DataFrame, column: str, y: np.ndarray, prediction: np.ndarray, task: str, threshold: float | None
) -> dict:
    """Compare errors between groups. Numbers are split into quarters."""
    series = rows[column].reset_index(drop=True)
    if is_numeric(series) and series.nunique() > 8:
        groups = (
            pd.qcut(series, 4, duplicates="drop").astype(str).str.replace(r"[(\[](.+), (.+)\]", r"\1 to \2", regex=True)
        )
        groups = groups.where(series.notna(), "missing")
    else:
        groups = series.astype("object").where(series.notna(), "missing").astype(str)
    table = []
    label = None
    if task == "binary":
        label = prediction[:, 1] >= threshold
    elif task == "multiclass":
        label = prediction.argmax(1)
    for name, index in groups.groupby(groups).groups.items():
        index = np.asarray(index)
        if len(index) < 15:
            continue
        actual = y[index]
        entry: dict = {"group": str(name), "rows": len(index)}
        if task == "binary":
            chosen = label[index]
            yes, no = actual == 1, actual == 0
            entry |= {
                "actual_rate": float(yes.mean()),
                "selected": float(chosen.mean()),
                "found": float(chosen[yes].mean()) if yes.any() else None,
                "false_alarm": float(chosen[no].mean()) if no.any() else None,
                "auc": float(roc_auc_score(actual, prediction[index, 1])) if yes.any() and no.any() else None,
            }
        elif task == "multiclass":
            entry["accuracy"] = float((label[index] == actual).mean())
        else:
            entry |= {
                "error": float(mean_absolute_error(actual, prediction[index])),
                "bias": float((prediction[index] - actual).mean()),
            }
        table.append(entry)
    if len(table) < 2:
        raise AgentError(
            f"'{column}' does not have two groups with at least 15 test rows each, so groups cannot be compared."
        )
    result: dict = {"column": column, "groups": table}
    if task == "binary":
        found = [g["found"] for g in table if g["found"] is not None]
        selected = [g["selected"] for g in table]
        result["opportunity_gap"] = max(found) - min(found) if found else None
        result["impact_ratio"] = min(selected) / max(selected) if max(selected) else None
        # The 'four-fifths rule' is a US employment screening guideline. It is a prompt to look, not a proof.
        result["flag"] = bool(result["impact_ratio"] is not None and result["impact_ratio"] < 0.8)
    else:
        key = "accuracy" if task == "multiclass" else "error"
        values = [g[key] for g in table]
        result["gap"] = max(values) - min(values)
        result["flag"] = bool(max(values) > 1.25 * max(min(values), 1e-9))
    return result


def stress_test(predict: Callable, rows: pd.DataFrame, y: np.ndarray, columns: list[str], task: str) -> list[dict]:
    """How the score holds up as cells go missing at random."""
    rng = np.random.default_rng(SEED)
    if len(rows) > 1500:
        picks = rng.choice(len(rows), 1500, replace=False)
        rows, y = rows.iloc[picks], y[picks]
    points = [{"missing": 0.0, "score": score(task, y, predict(rows))}]
    for share in (0.1, 0.2, 0.4):
        damaged = rows.copy()
        for column in columns:
            holes = rng.random(len(rows)) < share
            damaged[column] = damaged[column].astype("float64" if is_numeric(damaged[column]) else "object").mask(holes)
        points.append({"missing": share, "score": score(task, y, predict(damaged))})
    return points


def drift(reference: pd.DataFrame, fresh: pd.DataFrame, columns: list[str]) -> dict:
    """Has the world changed since training? Population stability index per column, plus a KS test for numbers."""
    absent = [c for c in columns if c not in fresh.columns]
    if absent:
        raise AgentError(f"The new file is missing columns the model needs: {', '.join(absent[:6])}.")
    table = []
    for column in columns:
        old, new = reference[column], fresh[column]
        entry: dict = {
            "column": column,
            "missing_before": float(old.isna().mean()),
            "missing_now": float(new.isna().mean()),
        }
        if is_numeric(old) and is_numeric(new) and old.nunique() > 10:
            a, b = old.dropna().astype("float64"), new.dropna().astype("float64")
            edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
            edges[0], edges[-1] = -np.inf, np.inf
            p, q = np.histogram(a, edges)[0], np.histogram(b, edges)[0]
            if len(b):
                test = ks_2samp(a, b)
                entry |= {"ks": float(test.statistic), "p_value": float(test.pvalue)}
        else:
            if is_numeric(old) and is_numeric(new):
                old, new = old.astype("float64"), new.astype("float64")  # so that 1 and 1.0 are the same value
            a, b = old.astype(str).value_counts(), new.astype(str).value_counts()
            names = a.index.union(b.index)
            p, q = a.reindex(names, fill_value=0).to_numpy(), b.reindex(names, fill_value=0).to_numpy()
            entry["new_values"] = [str(v) for v in b.index.difference(a.index)[:5]]
        # Half a pseudo-count per bin, so an empty bin does not make the index infinite.
        p, q = (p + 0.5) / (p + 0.5).sum(), (q + 0.5) / (q + 0.5).sum()
        entry["psi"] = float(((q - p) * np.log(q / p)).sum())
        entry["level"] = "high" if entry["psi"] > 0.25 else "moderate" if entry["psi"] > 0.1 else "low"
        table.append(entry)
    table.sort(key=lambda e: -e["psi"])
    return {"columns": table, "rows": len(fresh), "drifted": sum(e["level"] == "high" for e in table)}
