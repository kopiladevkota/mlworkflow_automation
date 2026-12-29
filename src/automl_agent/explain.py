"""Why the model says what it says. Everything works on the original columns, not on encoded ones."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .search import score
from .util import SEED, is_numeric

Predict = Callable[[pd.DataFrame], np.ndarray]


def permutation_importance(
    predict: Predict, rows: pd.DataFrame, y: np.ndarray, columns: list[str], task: str, repeats: int = 4
) -> list[dict]:
    """How much the test score falls when one column is shuffled."""
    rng = np.random.default_rng(SEED)
    if len(rows) > 1200:
        picks = rng.choice(len(rows), 1200, replace=False)
        rows, y = rows.iloc[picks], y[picks]
    rows = rows.reset_index(drop=True)
    full = score(task, y, predict(rows))
    result = []
    for column in columns:
        drops = []
        stacked = pd.concat([rows] * repeats, ignore_index=True)
        order = np.concatenate([rng.permutation(len(rows)) + i * len(rows) for i in range(repeats)])
        stacked[column] = stacked[column].take(order).reset_index(drop=True)
        prediction = predict(stacked)
        for i in range(repeats):
            part = slice(i * len(rows), (i + 1) * len(rows))
            drops.append(full - score(task, y, prediction[part]))
        result.append({"column": column, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    return sorted(result, key=lambda r: -r["importance"])


def shapley(
    value: Callable[[pd.DataFrame], np.ndarray],
    row: pd.DataFrame,
    background: pd.DataFrame,
    columns: list[str],
    permutations: int = 6,
    seed: int = SEED,
) -> dict:
    """Shapley values for one row by antithetic permutation sampling (Štrumbelj & Kononenko, 2014).

    Starting from a background row, columns are switched to this row's values one
    at a time in random order. Each column is credited with the change it causes.
    Every order is also walked backwards, which cancels much of the noise. The
    contributions add up to prediction minus average exactly, by construction.
    """
    rng = np.random.default_rng(seed)
    d, b = len(columns), len(background)
    both = pd.concat([row[columns], background[columns]], ignore_index=True)
    orders = []
    for _ in range(permutations):
        order = rng.permutation(d)
        orders += [order, order[::-1]]
    masks = np.zeros((len(orders), d + 1, d), dtype=bool)
    for i, order in enumerate(orders):
        for step in range(d):
            masks[i, step + 1 :, order[step]] = True
    flat = np.repeat(masks.reshape(-1, d), b, axis=0)
    back = np.tile(np.arange(1, b + 1), len(orders) * (d + 1))
    hybrid = pd.DataFrame(
        {
            c: both[c].take(np.where(flat[:, j], 0, back)).to_numpy()
            if is_numeric(both[c]) or both[c].dtype == bool
            else both[c].take(np.where(flat[:, j], 0, back)).reset_index(drop=True)
            for j, c in enumerate(columns)
        }
    )
    output = value(hybrid).reshape(len(orders), d + 1, b).mean(axis=2)
    contributions = np.zeros((len(orders), d))
    for i, order in enumerate(orders):
        contributions[i, order] = np.diff(output[i])
    pairs = contributions.reshape(permutations, 2, d).mean(axis=1)
    error = pairs.std(axis=0, ddof=1) / np.sqrt(permutations) if permutations > 1 else np.zeros(d)
    return {
        "base": float(output[:, 0].mean()),
        "prediction": float(output[:, -1].mean()),
        "values": contributions.mean(axis=0),
        "error": error,
    }


def partial_dependence(value: Callable, rows: pd.DataFrame, column: str, grid_size: int = 16) -> dict:
    """The average prediction as one column moves and everything else stays put."""
    sample = rows if len(rows) <= 120 else rows.sample(120, random_state=SEED)
    series = rows[column].dropna()
    numeric = is_numeric(series) and series.nunique() > 8
    if numeric:
        whole = pd.api.types.is_integer_dtype(series)
        grid = np.unique(np.quantile(series.astype("float64"), np.linspace(0.02, 0.98, grid_size)))
        grid = np.unique(np.round(grid)) if whole else grid
    else:
        grid = series.value_counts().head(12).index.to_list()
        grid = sorted(grid) if is_numeric(series) else grid
    stacked = pd.concat([sample] * len(grid), ignore_index=True)
    stacked[column] = pd.Series(
        np.repeat(np.asarray(grid, dtype=object if not is_numeric(series) else float), len(sample))
    )
    output = value(stacked).reshape(len(grid), len(sample))
    return {
        "column": column,
        "numeric": numeric,
        "grid": [float(g) if numeric else str(g) for g in grid],
        "mean": output.mean(axis=1),
        "low": np.quantile(output, 0.1, axis=1),
        "high": np.quantile(output, 0.9, axis=1),
    }


def counterfactual(
    value: Callable, row: pd.DataFrame, rows: pd.DataFrame, columns: list[str], threshold: float, max_changes: int = 3
) -> dict:
    """The fewest, smallest changes that would flip a yes/no decision."""
    start = float(value(row)[0])
    want_up = start < threshold
    current, changes, now = row.copy(), [], start
    for _ in range(max_changes):
        options: list[tuple[str, object, float]] = []
        frames = []
        for column in columns:
            if any(c["column"] == column for c in changes):
                continue
            series, old = rows[column].dropna(), current[column].iloc[0]
            if is_numeric(series):
                spread = float(series.quantile(0.95) - series.quantile(0.05)) or 1.0
                points = np.unique(np.quantile(series.astype("float64"), np.linspace(0.05, 0.95, 13)))
                if pd.api.types.is_integer_dtype(series):
                    points = np.unique(np.round(points))
                else:
                    points = np.unique([float(f"{p:.3g}") for p in points])
                choices = [(p, 0.0 if pd.isna(old) else abs(p - float(old)) / spread) for p in points]
            else:
                choices = [(v, 0.6) for v in series.value_counts().head(10).index if v != old]
            for new, cost in choices:
                changed = current.copy()
                changed[column] = pd.Series([new], index=changed.index, dtype=object).infer_objects()
                frames.append(changed)
                options.append((column, new, cost))
        if not options:
            break
        outputs = value(pd.concat(frames, ignore_index=True))
        gain = outputs - now if want_up else now - outputs
        flips = outputs >= threshold if want_up else outputs < threshold
        costs = np.array([o[2] for o in options])
        pick = int(np.argmin(np.where(flips, costs, np.inf))) if flips.any() else int(np.argmax(gain))
        if not flips.any() and gain[pick] <= 0:
            break
        column, new, _ = options[pick]
        changes.append({"column": column, "from": current[column].iloc[0], "to": new})
        current, now = frames[pick], float(outputs[pick])
        if flips.any():
            return {"found": True, "start": start, "end": now, "threshold": threshold, "changes": changes}
    return {"found": False, "start": start, "end": now, "threshold": threshold, "changes": changes}
