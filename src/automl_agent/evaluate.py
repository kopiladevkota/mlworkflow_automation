"""Scoring on held-out rows, with uncertainty, against a baseline, ending in a plain verdict."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
    root_mean_squared_error,
)

from .search import score
from .util import SEED, fmt, pct

PRIMARY = {"binary": "ROC AUC", "multiclass": "ROC AUC (one class against the rest)", "regression": "R²"}


def best_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    """The probability cut-off with the best F1 on out-of-fold predictions."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(np.clip(thresholds[int(np.argmax(f1[:-1]))], 0.01, 0.99))


def bootstrap(y: np.ndarray, prediction: np.ndarray, task: str, rounds: int = 400) -> tuple[float, float]:
    """95% interval for the primary score, from resampling the test rows."""
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        if task != "regression" and len(np.unique(y[rows])) < len(np.unique(y)):
            continue
        values.append(score(task, y[rows], prediction[rows]))
    return (
        (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
        if values
        else (float("nan"), float("nan"))
    )


def evaluate(
    task: str, y: np.ndarray, prediction: np.ndarray, y_train: np.ndarray, threshold: float | None, classes: list | None
) -> dict:
    low, high = bootstrap(y, prediction, task)
    result: dict = {
        "task": task,
        "metric": PRIMARY[task],
        "score": score(task, y, prediction),
        "low": low,
        "high": high,
        "rows": len(y),
    }
    if task == "regression":
        base = np.full(len(y), y_train.mean())
        result["metrics"] = {
            "R²": r2_score(y, prediction),
            "RMSE": root_mean_squared_error(y, prediction),
            "MAE": mean_absolute_error(y, prediction),
            "Median error": float(np.median(np.abs(y - prediction))),
        }
        result["baseline"] = {
            "name": "Always predicting the average",
            "R²": r2_score(y, base),
            "RMSE": root_mean_squared_error(y, base),
            "MAE": mean_absolute_error(y, base),
        }
        picks = np.random.default_rng(SEED).permutation(len(y))[:400]
        result["scatter"] = {"actual": y[picks], "predicted": prediction[picks]}
        return result
    majority = int(np.bincount(y_train).argmax())
    if task == "binary":
        positive = prediction[:, 1]
        label = (positive >= threshold).astype(int)
        fpr, tpr, _ = roc_curve(y, positive)
        precision, recall, _ = precision_recall_curve(y, positive)
        result["metrics"] = {
            "ROC AUC": result["score"],
            "Average precision": average_precision_score(y, positive),
            "Accuracy": accuracy_score(y, label),
            "Balanced accuracy": balanced_accuracy_score(y, label),
            "F1": f1_score(y, label, zero_division=0),
            "Precision": precision_score(y, label, zero_division=0),
            "Recall": recall_score(y, label, zero_division=0),
            "Brier score": brier_score_loss(y, positive),
        }
        result["baseline"] = {
            "name": f"Always answering '{classes[majority]}'",
            "ROC AUC": 0.5,
            "Accuracy": float((y == majority).mean()),
            "Average precision": float(y.mean()),
            "Balanced accuracy": 0.5,
        }
        result["roc"] = {"x": thin(fpr), "y": thin(tpr)}
        result["pr"] = {"x": thin(recall), "y": thin(precision)}
        result["calibration"] = calibration(y, positive)
        result["threshold"] = threshold
        result["thresholds"] = threshold_table(y, positive)
    else:
        label = prediction.argmax(1)
        result["metrics"] = {
            "ROC AUC": result["score"],
            "Accuracy": accuracy_score(y, label),
            "Balanced accuracy": balanced_accuracy_score(y, label),
            "Macro F1": f1_score(y, label, average="macro", zero_division=0),
            "Log loss": log_loss(y, prediction, labels=list(range(prediction.shape[1]))),
        }
        result["baseline"] = {
            "name": f"Always answering '{classes[majority]}'",
            "ROC AUC": 0.5,
            "Accuracy": float((y == majority).mean()),
            "Balanced accuracy": 1 / prediction.shape[1],
        }
    result["confusion"] = confusion_matrix(y, label, labels=list(range(prediction.shape[1])))
    return result


def thin(values: np.ndarray, limit: int = 120) -> np.ndarray:
    if len(values) <= limit:
        return values
    return values[np.unique(np.linspace(0, len(values) - 1, limit).round().astype(int))]


def threshold_table(y: np.ndarray, probability: np.ndarray) -> list[dict]:
    """Confusion counts for every threshold, so the app can price mistakes without calling the model."""
    rows = []
    for t in np.arange(0.01, 1.0, 0.01):
        flagged = probability >= t
        rows.append(
            {
                "t": round(float(t), 2),
                "tp": int((flagged & (y == 1)).sum()),
                "fp": int((flagged & (y == 0)).sum()),
                "fn": int((~flagged & (y == 1)).sum()),
                "tn": int((~flagged & (y == 0)).sum()),
            }
        )
    return rows


def calibration(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> dict:
    """When the model says 70%, does it happen 70% of the time?"""
    edges = np.unique(np.quantile(probability, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, probability, side="right") - 1, 0, max(0, len(edges) - 2))
    points = []
    for b in np.unique(which):
        inside = which == b
        points.append(
            {
                "predicted": float(probability[inside].mean()),
                "actual": float(y[inside].mean()),
                "rows": int(inside.sum()),
            }
        )
    error = sum(p["rows"] * abs(p["predicted"] - p["actual"]) for p in points) / len(y)
    return {"points": points, "error": float(error)}


def verdict(result: dict, target: str, y: np.ndarray) -> dict:
    """Say plainly whether the model is worth using. 'No signal' is a valid, useful answer."""
    value, low, task = result["score"], result["low"], result["task"]
    chance = 0.0 if task == "regression" else 0.5
    weak, strong = (0.3, 0.7) if task == "regression" else (0.65, 0.8)
    interval = f"{fmt(value)} (95% interval {fmt(low)} to {fmt(result['high'])})"
    fewest = len(y) if task == "regression" else int(np.bincount(y).min())
    caution = ""
    if fewest < 30:
        what = "test rows" if task == "regression" else "test rows of the rarest outcome"
        caution = f" The test had only {fewest} {what}, so treat this as provisional."
    if not low > chance:
        return {
            "level": "none",
            "title": "No usable signal found",
            "text": f"On rows it had never seen, the best model scored {result['metric']} {interval}. That interval includes "
            f"{fmt(chance)}, which is what guessing gets, so there is no evidence that these columns predict {target}. "
            + (
                f"With only {fewest} examples to test on, a modest signal could have been missed."
                if fewest < 30
                else "Different columns would help more than further tuning."
            ),
        }
    if value < weak:
        return {
            "level": "weak",
            "title": "A faint signal",
            "text": f"{result['metric']} {interval}. Better than guessing, but too weak to act on row by row."
            + caution,
        }
    if value < strong:
        return {
            "level": "useful",
            "title": "A useful model",
            "text": f"{result['metric']} {interval}. Good enough to rank or prioritise, with a person checking what matters."
            + caution,
        }
    if value > 0.995:
        return {
            "level": "suspicious",
            "title": "Almost too good",
            "text": f"{result['metric']} {interval}. Scores like this are rare in practice. Either the task is easy or a column gives the answer away, so check the inputs below."
            + caution,
        }
    return {
        "level": "strong",
        "title": "A strong model",
        "text": f"{result['metric']} {interval}, measured once on {pct(result['share'], 0)} of the rows, set aside before anything was learned."
        + caution,
    }
