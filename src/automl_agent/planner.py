"""Decides how to treat each column. Every decision is recorded with its evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .codegen import load_source, pipeline_source
from .profile import pair_strength, role_of, task_for, to_number
from .util import SEED, AgentError, fmt, is_numeric, pct

POSITIVE_WORDS = {
    "yes",
    "1",
    "true",
    "t",
    "y",
    "positive",
    "churned",
    "fraud",
    "default",
    "1.0",
    ">50k",
    "malignant",
    "won",
}


@dataclass
class Decision:
    stage: str
    title: str
    reason: str
    level: str = "info"  # info, good, warning or critical
    evidence: dict = field(default_factory=dict)
    column: str | None = None
    question: str | None = None  # set when a person needs to confirm it

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Settings:
    """What the user has asked for. Everything else is decided from the data."""

    drop: list[str] = field(default_factory=list)
    keep: list[str] = field(default_factory=list)
    formulas: list[dict] = field(default_factory=list)  # {name, formula, code, uses}
    task: str | None = None
    time_column: str | None = None
    engineer: bool = True


def prepare_target(
    frame: pd.DataFrame, target: str, settings: Settings
) -> tuple[pd.DataFrame, np.ndarray, dict, list[Decision]]:
    """Drop unusable rows, settle the task and encode the outcome as numbers."""
    if target not in frame.columns:
        raise AgentError(f"There is no column called '{target}'.")
    decisions: list[Decision] = []
    before = len(frame)
    frame = frame.drop_duplicates()
    if len(frame) < before:
        decisions.append(
            Decision(
                "clean",
                f"Removed {before - len(frame):,} duplicate rows",
                "A copied row could sit in both training and test data and inflate the score.",
                "good",
            )
        )
    known = frame[target].notna()
    if not known.all():
        decisions.append(
            Decision(
                "clean",
                f"Dropped {int((~known).sum()):,} rows with no {target}",
                "Rows without an outcome cannot teach or test a model.",
                column=target,
            )
        )
        frame = frame[known]
    values = frame[target]
    task = settings.task or task_for(values)
    info: dict[str, Any] = {"target": target, "classes": None, "positive": None, "log_target": False}
    if task == "regression":
        number = values.astype("float64") if is_numeric(values) else to_number(values)
        frame, number = frame[number.notna().to_numpy()], number[number.notna()]
        if number.nunique() < 3:
            raise AgentError(
                f"'{target}' has fewer than three different values, so it cannot be predicted as a number."
            )
        y = number.to_numpy(dtype="float64")
        info["task"] = "regression"
        skew = float(pd.Series(y).skew())
        if skew > 2 and y.min() >= 0:
            info["log_target"] = True
            decisions.append(
                Decision(
                    "plan",
                    f"Learn the logarithm of {target}",
                    f"{target} has a long right tail (skewness {fmt(skew, 1)}). On a log scale, a few huge "
                    "values no longer dominate training. Predictions are converted back.",
                    column=target,
                )
            )
    else:
        # 1.0 and 1 are the same label.
        if is_numeric(values) and np.allclose(values, np.round(values)):
            values = values.astype("int64")
        labels = values.astype(str).str.strip()
        counts = labels.value_counts()
        rare = counts[counts < 10].index
        if len(rare) and len(counts) - len(rare) >= 2:
            keep = ~labels.isin(rare)
            decisions.append(
                Decision(
                    "clean",
                    f"Set aside {len(rare)} rare outcomes ({int((~keep).sum())} rows)",
                    "Fewer than 10 examples are too few to learn from and to test on.",
                    "warning",
                    column=target,
                )
            )
            frame, labels = frame[keep.to_numpy()], labels[keep]
            counts = labels.value_counts()
        if len(counts) < 2:
            raise AgentError(f"'{target}' only has one usable outcome, so there is nothing to predict.")
        if len(counts) > 30:
            raise AgentError(f"'{target}' has {len(counts)} different outcomes. Pick a column with 30 or fewer.")
        if len(counts) == 2:
            positive = next((c for c in counts.index if c.lower() in POSITIVE_WORDS), counts.index[-1])
            classes = [c for c in counts.index if c != positive] + [positive]
            info |= {"task": "binary", "positive": positive}
        else:
            classes = sorted(counts.index, key=lambda v: (0, float(v), "") if _is_float(v) else (1, 0.0, v))
            info["task"] = "multiclass"
        info["classes"] = classes
        info["counts"] = {c: int(counts[c]) for c in classes}
        y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
        smallest = counts.min() / counts.sum()
        if smallest < 0.2:
            decisions.append(
                Decision(
                    "plan",
                    "Judge models by ranking, not accuracy",
                    f"Only {pct(smallest)} of rows are '{counts.idxmin()}'. Always guessing '{counts.idxmax()}' would already score "
                    f"{pct(counts.max() / counts.sum())} accuracy, so accuracy would mislead. Models are compared on ROC AUC, and the "
                    "decision threshold is tuned afterwards rather than by reweighting, which would distort the probabilities.",
                    evidence={"counts": info["counts"]},
                )
            )
    return frame.reset_index(drop=True), y, info, decisions


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def make_folds(task: str, n_splits: int, y: np.ndarray):
    if task == "regression":
        return KFold(n_splits, shuffle=True, random_state=SEED)
    return StratifiedKFold(min(n_splits, int(np.bincount(y).min())), shuffle=True, random_state=SEED)


def single_score(column: pd.Series, y: np.ndarray, task: str) -> float:
    """How well one column predicts the outcome alone: cross-validated AUC, or R² for numbers."""
    if is_numeric(column) or pd.api.types.is_bool_dtype(column):
        x = column.astype("float64").to_numpy()
    else:
        x = pd.factorize(column.astype("string").fillna("missing"))[0].astype("float64")
    x = np.nan_to_num(np.clip(x, -1e30, 1e30), nan=-1e31).reshape(-1, 1)
    leaf = max(5, len(y) // 100)
    if task == "regression":
        model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=leaf, random_state=SEED)
        return float(r2_score(y, cross_val_predict(model, x, y, cv=make_folds(task, 3, y))))
    model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=leaf, random_state=SEED)
    probability = cross_val_predict(model, x, y, cv=make_folds(task, 3, y), method="predict_proba")
    if task == "binary":
        return float(roc_auc_score(y, probability[:, 1]))
    return float(roc_auc_score(y, probability, multi_class="ovr", average="macro"))


def empty_recipe() -> dict[str, Any]:
    return {
        "target": None,
        "task": "regression",
        "classes": None,
        "positive": None,
        "log_target": False,
        "inputs": [],
        "dropped": {},
        "normalise": {},
        "to_number": [],
        "boolean": [],
        "placeholder": {},
        "dates": {},
        "features": [],
        "clip": {},
        "log": [],
        "numeric": [],
        "categorical": [],
        "high_cardinality": [],
        "text": [],
    }


def placeholder_in(series: pd.Series) -> float | None:
    """Find codes such as -1 or 999 that stand for 'unknown' in an otherwise ordinary column."""
    values = series.dropna().astype("float64")
    if values.nunique() < 5:
        return None
    for code in (-1, -9, -99, -999, -9999, 999, 9999, 99999):
        share = float((values == code).mean())
        rest = values[values != code]
        if share < 0.03 or not len(rest):
            continue
        if (code < 0 and rest.min() >= 0) or (code > 0 and code > 4 * rest.quantile(0.995)):
            return float(code)
    return None


def build_plan(train: pd.DataFrame, y: np.ndarray, info: dict, settings: Settings) -> tuple[dict, list[Decision]]:
    """Look only at training rows and choose a treatment for every column."""
    task, target = info["task"], info["target"]
    decisions: list[Decision] = []
    recipe = {
        **empty_recipe(),
        "target": target,
        "task": task,
        "classes": info["classes"],
        "positive": info["positive"],
        "log_target": info["log_target"],
    }
    n = len(train)
    if n > 20_000:
        picks = np.sort(np.random.default_rng(SEED).choice(n, 20_000, replace=False))
        sample, y_sample = train.iloc[picks], y[picks]
    else:
        sample, y_sample = train, y

    def drop(column: str, title: str, reason: str, level: str = "info", **kw):
        recipe["dropped"][column] = title
        decisions.append(Decision("clean", title, reason, level, column=column, **kw))

    alone: dict[str, float] = {}
    for column in [c for c in train.columns if c != target]:
        series = train[column]
        role = role_of(series)
        if column in settings.drop:
            drop(column, f"Left out {column}", "You asked for this.")
            continue
        if role == "constant":
            drop(column, f"Dropped {column}", "It has the same value in every row.")
            continue
        if role == "id" and column not in settings.keep:
            drop(
                column,
                f"Dropped {column}",
                "It is different in almost every row, so a model would memorise rows instead of learning.",
                evidence={"unique": int(series.nunique()), "rows": n},
            )
            continue
        if series.isna().mean() > 0.6 and column not in settings.keep:
            drop(
                column,
                f"Dropped {column}",
                f"{pct(series.isna().mean(), 0)} of its values are missing, too many to fill in reliably.",
                "warning",
            )
            continue
        if role in {"numeric", "number_text", "categorical", "boolean"}:
            values = to_number(sample[column]) if role == "number_text" else sample[column]
            alone[column] = single_score(values, y_sample, task)
            if alone[column] > 0.995 and column not in settings.keep:
                measure = "R²" if task == "regression" else "ROC AUC"
                drop(
                    column,
                    f"Blocked {column} as a likely answer leak",
                    f"On its own it predicts {target} almost perfectly ({measure} {alone[column]:.3f}). A column like this usually "
                    "records the outcome itself, or something known only afterwards. The score would look superb and the model "
                    "would fail in real use.",
                    "critical",
                    evidence={"score_alone": alone[column]},
                    question=f"If {column} really is known before {target}, say: keep {column}",
                )
                continue
        if role == "number_text":
            recipe["to_number"].append(column)
            recipe["numeric"].append(column)
            decisions.append(
                Decision(
                    "clean", f"Converted {column} to numbers", "Its numbers were stored as text.", "good", column=column
                )
            )
        elif role == "numeric":
            recipe["numeric"].append(column)
            code = placeholder_in(series)
            if code is not None:
                recipe["placeholder"][column] = code
                share = float((series == code).mean())
                decisions.append(
                    Decision(
                        "clean",
                        f"Read {fmt(code)} in {column} as 'not applicable'",
                        f"{pct(share)} of rows hold {fmt(code)} while every other value is on a normal scale, so it is a code, not a "
                        "quantity. Those rows are flagged and their value is treated as missing.",
                        "good",
                        {"share": share},
                        column,
                    )
                )
        elif role == "boolean":
            recipe["boolean"].append(column)
            recipe["numeric"].append(column)
        elif role == "datetime":
            start = pd.to_datetime(series, errors="coerce", format="mixed").min()
            recipe["dates"][column] = str(start)
            recipe["numeric"] += [f"{column}_month", f"{column}_weekday", f"{column}_days"]
            decisions.append(
                Decision(
                    "features",
                    f"Split {column} into month, weekday and elapsed days",
                    "Models cannot read a date directly, but they can learn seasons and trends from its parts.",
                    "good",
                    column=column,
                )
            )
        elif role == "text":
            recipe["text"].append(column)
            decisions.append(
                Decision(
                    "features",
                    f"Read {column} as free text",
                    "Its words and word pairs are weighted (TF-IDF) and condensed into 20 topics.",
                    "good",
                    column=column,
                )
            )
        else:
            text = series.dropna().astype(str)
            variants = text.nunique() - text.str.strip().str.lower().nunique()
            if variants:
                recipe["normalise"][column] = variants
                decisions.append(
                    Decision(
                        "clean",
                        f"Merged {variants} spelling variants in {column}",
                        "Values that differ only in capitals or spaces mean the same thing.",
                        "good",
                        column=column,
                    )
                )
            if series.nunique() > 25:
                recipe["high_cardinality"].append(column)
                decisions.append(
                    Decision(
                        "features",
                        f"Target-encoded {column}",
                        f"It has {series.nunique()} categories. One column each would be too sparse, so each category becomes "
                        "its smoothed average outcome, computed out of fold to avoid leaking the answer.",
                        column=column,
                    )
                )
            else:
                recipe["categorical"].append(column)
        recipe["inputs"].append(column)

    _drop_redundant(sample, recipe, alone, settings, decisions)
    _flag_dominant(alone, recipe, task, target, settings, decisions)
    gaps = [c for c in recipe["inputs"] if train[c].isna().any() and c in recipe["numeric"]]
    if gaps:
        decisions.append(
            Decision(
                "clean",
                f"Filled gaps in {_join(gaps)}",
                "Gaps take the training median, and a flag column records which rows were filled, because missingness itself can be informative.",
                "good",
                evidence={c: float(train[c].isna().mean()) for c in gaps},
            )
        )
    _limit_tails(train, recipe, decisions)
    for formula in settings.formulas:
        if all(c in recipe["numeric"] for c in formula["uses"]):
            recipe["features"].append(
                {"name": formula["name"], "code": formula["code"], "uses": formula["uses"], "source": "you"}
            )
            recipe["numeric"].append(formula["name"])
            decisions.append(
                Decision("features", f"Added {formula['name']}", f"You asked for it: {formula['formula']}", "good")
            )
    if not (recipe["numeric"] or recipe["categorical"] or recipe["high_cardinality"] or recipe["text"]):
        raise AgentError("No usable input columns are left after cleaning.")
    recipe["alone"] = alone
    return recipe, decisions


def _join(names: list[str], limit: int = 4) -> str:
    if len(names) > limit:
        return f"{', '.join(names[:limit])} and {len(names) - limit} more columns"
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _drop_redundant(sample: pd.DataFrame, recipe: dict, alone: dict, settings: Settings, decisions: list[Decision]):
    names = [c for c in recipe["inputs"] if c in alone]
    if len(names) > 60:
        return
    small = sample if len(sample) <= 3000 else sample.sample(3000, random_state=SEED)
    data = {}
    for c in names:
        if c in recipe["to_number"]:
            data[c] = to_number(small[c])
        else:
            data[c] = small[c] if is_numeric(small[c]) else small[c].astype("string")
    for a, b in combinations(names, 2):
        if a in recipe["dropped"] or b in recipe["dropped"] or a in settings.keep or b in settings.keep:
            continue
        # A number and a category are redundant only when each determines the other.
        if data[a].nunique() != data[b].nunique() and not (is_numeric(data[a]) and is_numeric(data[b])):
            continue
        if (sample[a].isna() != sample[b].isna()).any() or pair_strength(data[a], data[b]) < 0.999:
            continue
        gone, kept = (b, a) if alone[a] >= alone[b] - 1e-9 else (a, b)
        for key in ("numeric", "categorical", "high_cardinality", "to_number", "boolean", "inputs"):
            if gone in recipe[key]:
                recipe[key].remove(gone)
        recipe["normalise"].pop(gone, None)
        recipe["dropped"][gone] = f"Dropped {gone}"
        decisions.append(
            Decision(
                "clean",
                f"Dropped {gone}",
                f"It repeats {kept} exactly, and splitting one signal over two columns blurs the explanations.",
                column=gone,
            )
        )


def _flag_dominant(alone: dict, recipe: dict, task: str, target: str, settings: Settings, decisions: list[Decision]):
    ranked = sorted(((s, c) for c, s in alone.items() if c in recipe["inputs"]), reverse=True)
    if len(ranked) < 3 or task == "regression":
        return
    (first, name), (second, _) = ranked[0], ranked[1]
    if first > 0.72 and first - second > 0.07 and name not in settings.keep:
        decisions.append(
            Decision(
                "trust",
                f"Check when {name} becomes known",
                f"{name} alone reaches ROC AUC {first:.3f}, well ahead of the next column at {second:.3f}. That can be real, or it can be "
                f"information that only exists once {target} has happened.",
                "warning",
                evidence={"score_alone": first, "next_best": second},
                column=name,
                question=f"If {name} is not known in advance, say: drop {name}",
            )
        )


def _limit_tails(train: pd.DataFrame, recipe: dict, decisions: list[Decision]):
    clipped, logged = [], []
    for column in recipe["numeric"]:
        if column not in train.columns or column in recipe["boolean"]:
            continue
        values = (
            to_number(train[column]) if column in recipe["to_number"] else train[column].astype("float64")
        ).dropna()
        values = values[values != recipe["placeholder"].get(column)]
        if values.nunique() < 15:
            continue
        skew = float(values.skew())
        if skew > 2 and values.min() >= 0:
            recipe["log"].append(column)
            logged.append(column)
        elif abs(values.kurt()) > 6:
            low, high = values.quantile([0.005, 0.995])
            if low < high:
                recipe["clip"][column] = [float(low), float(high)]
                clipped.append(column)
    if logged:
        decisions.append(
            Decision(
                "clean",
                f"Compressed the long tails of {_join(logged)}",
                "On a log scale, a few very large values no longer drown out the rest. Order is preserved.",
                "good",
            )
        )
    if clipped:
        decisions.append(
            Decision(
                "clean",
                f"Capped extreme values in {_join(clipped)}",
                "Values beyond the 0.5th and 99.5th training percentiles are pulled in to those limits. No rows are deleted.",
                "good",
            )
        )


def propose_features(train: pd.DataFrame, y: np.ndarray, recipe: dict) -> list[dict]:
    """Search ratios, products and differences for pairs that beat both of their parents."""
    task, alone = recipe["task"], recipe["alone"]
    originals = [c for c in recipe["numeric"] if c in alone and c not in recipe["boolean"]]
    top = sorted(originals, key=lambda c: -alone[c])[:6]
    if len(top) < 2:
        return []
    if len(train) > 5000:
        picks = np.sort(np.random.default_rng(SEED).choice(len(train), 5000, replace=False))
        train, y = train.iloc[picks], y[picks]
    helpers = load_source(pipeline_source({**recipe, "features": [{"name": "_", "code": "safe_divide(1.0, 1.0)"}]}))
    numbers = {c: to_number(train[c]) if c in recipe["to_number"] else train[c].astype("float64") for c in top}
    numbers = {c: v.mask(v == recipe["placeholder"].get(c)) for c, v in numbers.items()}
    base = {c: single_score(numbers[c], y, task) for c in top}
    found = []
    for a, b in combinations(top, 2):
        trials = [
            (f"{a}_per_{b}", f"safe_divide(df[{a!r}], df[{b!r}])"),
            (f"{b}_per_{a}", f"safe_divide(df[{b!r}], df[{a!r}])"),
            (f"{a}_times_{b}", f"df[{a!r}] * df[{b!r}]"),
            (f"{a}_minus_{b}", f"df[{a!r}] - df[{b!r}]"),
        ]
        table = pd.DataFrame(numbers)
        for name, code in trials:
            values = pd.Series(eval(code, {"df": table, "safe_divide": helpers["safe_divide"]}))  # noqa: S307 - our own template
            if values.nunique() < 5:
                continue
            gain = single_score(values, y, task) - max(base[a], base[b])
            if gain > 0.015 and name not in train.columns:
                found.append({"name": name, "code": code, "uses": [a, b], "gain": gain, "source": "agent"})
    chosen, used = [], set()
    for feature in sorted(found, key=lambda f: -f["gain"]):
        pair = frozenset(feature["uses"])
        if pair not in used:
            used.add(pair)
            chosen.append(feature)
    return chosen[:5]


def with_features(recipe: dict, features: list[dict]) -> dict:
    return {
        **recipe,
        "features": recipe["features"] + features,
        "numeric": recipe["numeric"] + [f["name"] for f in features],
    }
