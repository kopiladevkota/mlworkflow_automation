"""Model search: race cheap candidates, tune the finalists, blend them, all inside cross-validation."""

from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from .codegen import load_source, model_source
from .planner import make_folds
from .util import SEED

IN_BROWSER = sys.platform == "emscripten"
PARALLEL: dict[str, Any] = {} if IN_BROWSER else {"n_jobs": -1}

BUDGETS = {
    "quick": {"trials": 10, "seconds": 45, "folds": 3, "label": "Quick"},
    "balanced": {"trials": 30, "seconds": 150, "folds": 5, "label": "Balanced"},
    "thorough": {"trials": 90, "seconds": 600, "folds": 5, "label": "Thorough"},
}

LABELS = {
    "logistic": "Logistic regression",
    "ridge": "Ridge regression",
    "elastic_net": "Elastic net",
    "knn_classifier": "Nearest neighbours",
    "knn_regressor": "Nearest neighbours",
    "random_forest_classifier": "Random forest",
    "random_forest_regressor": "Random forest",
    "extra_trees_classifier": "Extra trees",
    "extra_trees_regressor": "Extra trees",
    "hist_gradient_boosting_classifier": "Histogram boosting",
    "hist_gradient_boosting_regressor": "Histogram boosting",
    "xgboost_classifier": "XGBoost",
    "xgboost_regressor": "XGBoost",
    "lightgbm_classifier": "LightGBM",
    "lightgbm_regressor": "LightGBM",
}
SIMPLE = {"logistic", "ridge", "elastic_net"}

# (kind, low, high, log scale) or a list of choices
SPACES: dict[str, dict[str, Any]] = {
    "logistic": {"C": ("float", 0.003, 30.0, True)},
    "ridge": {"alpha": ("float", 0.01, 300.0, True)},
    "elastic_net": {"alpha": ("float", 0.0005, 3.0, True), "l1_ratio": ("float", 0.05, 0.95, False)},
    "knn": {"n_neighbors": ("int", 3, 60, True), "weights": ["uniform", "distance"]},
    "random_forest": {
        "max_depth": [None, 6, 10, 16],
        "min_samples_leaf": ("int", 1, 20, True),
        "max_features": ("float", 0.2, 1.0, False),
    },
    "extra_trees": {
        "max_depth": [None, 8, 14, 20],
        "min_samples_leaf": ("int", 1, 20, True),
        "max_features": ("float", 0.2, 1.0, False),
    },
    "hist_gradient_boosting": {
        "learning_rate": ("float", 0.02, 0.25, True),
        "max_leaf_nodes": ("int", 6, 48, True),
        "min_samples_leaf": ("int", 5, 60, True),
        "l2_regularization": ("float", 0.001, 10.0, True),
        "max_iter": ("int", 60, 300, False),
    },
    "xgboost": {
        "learning_rate": ("float", 0.02, 0.25, True),
        "max_depth": ("int", 2, 8, False),
        "min_child_weight": ("float", 0.5, 20.0, True),
        "subsample": ("float", 0.6, 1.0, False),
        "colsample_bytree": ("float", 0.5, 1.0, False),
        "reg_lambda": ("float", 0.1, 20.0, True),
        "n_estimators": ("int", 60, 350, False),
    },
    "lightgbm": {
        "learning_rate": ("float", 0.02, 0.25, True),
        "num_leaves": ("int", 6, 48, True),
        "min_child_samples": ("int", 5, 60, True),
        "subsample": ("float", 0.6, 1.0, False),
        "colsample_bytree": ("float", 0.5, 1.0, False),
        "reg_lambda": ("float", 0.001, 10.0, True),
        "n_estimators": ("int", 60, 350, False),
    },
}


def family(key: str) -> str:
    return key.removesuffix("_classifier").removesuffix("_regressor")


def default_params(key: str, task: str) -> dict[str, Any]:
    kind = family(key)
    if kind == "logistic":
        return {"C": 1.0, "max_iter": 1000}
    if kind == "ridge":
        return {"alpha": 1.0}
    if kind == "elastic_net":
        return {"alpha": 0.05, "l1_ratio": 0.5, "max_iter": 5000}
    if kind == "knn":
        return {"n_neighbors": 15, "weights": "distance"}
    if kind in {"random_forest", "extra_trees"}:
        return {"n_estimators": 150, "min_samples_leaf": 2, "random_state": SEED, **PARALLEL}
    if kind == "hist_gradient_boosting":
        return {"max_iter": 120, "learning_rate": 0.08, "random_state": SEED}
    if kind == "xgboost":
        return {
            "n_estimators": 150,
            "learning_rate": 0.08,
            "max_depth": 4,
            "random_state": SEED,
            "tree_method": "hist",
            **PARALLEL,
        }
    return {
        "n_estimators": 150,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "subsample_freq": 1,
        "random_state": SEED,
        "verbose": -1,
        "deterministic": True,
        "force_row_wise": True,
        **PARALLEL,
    }


def candidates(task: str, n_rows: int) -> list[str]:
    suffix = "_regressor" if task == "regression" else "_classifier"
    keys = ["ridge", "elastic_net"] if task == "regression" else ["logistic"]
    keys += ["random_forest" + suffix, "extra_trees" + suffix, "hist_gradient_boosting" + suffix]
    if n_rows <= 20_000:
        keys.append("knn" + suffix)
    keys += [name + suffix for name in ("lightgbm", "xgboost") if importlib.util.find_spec(name)]
    return keys


def score(task: str, y: np.ndarray, prediction: np.ndarray) -> float:
    """The one number models are compared on. Higher is better."""
    if task == "regression":
        return float(r2_score(y, prediction))
    if task == "binary":
        return float(roc_auc_score(y, prediction[:, 1]))
    return float(roc_auc_score(y, prediction, multi_class="ovr", average="macro"))


@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray
    x_train: np.ndarray
    x_test: np.ndarray


class Evaluator:
    """Cross-validation with the preprocessing of each fold fitted once and reused.

    Learned preprocessing only ever sees that fold's training part, exactly as if
    the full pipeline were refitted for every model, at a fraction of the cost.
    """

    def __init__(
        self,
        table: pd.DataFrame,
        y: np.ndarray,
        task: str,
        make_preprocessor: Callable,
        folds: int,
        log_target: bool,
        time_ordered: bool = False,
    ):
        self.y, self.task, self.log_target = y, task, log_target
        self.y_fit = np.log1p(y) if log_target else y
        self.table = table
        splitter = TimeSeriesSplit(folds) if time_ordered else make_folds(task, folds, y)
        self.folds: list[Fold] = []
        for train, test in splitter.split(table, None if task == "regression" else y):
            preprocessor = make_preprocessor()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x_train = preprocessor.fit_transform(table.iloc[train], self.y_fit[train])
                x_test = preprocessor.transform(table.iloc[test])
            self.folds.append(
                Fold(train, test, np.asarray(x_train, dtype="float64"), np.asarray(x_test, dtype="float64"))
            )

    def restore(self, prediction: np.ndarray) -> np.ndarray:
        return np.expm1(prediction) if self.log_target else prediction

    def fit_predict(self, key: str, params: dict, fold: Fold, rows: np.ndarray | None = None) -> np.ndarray:
        namespace = load_source(model_source({"members": [{"key": key, "params": params, "weight": 1}]}, self.task))
        model = namespace["make_model"]()
        x, target = fold.x_train, self.y_fit[fold.train]
        if rows is not None:
            x, target = x[rows], target[rows]
            if params.get("n_neighbors", 0) > len(rows) // 2:
                # A learning-curve step can hold fewer rows than the tuned neighbourhood.
                return self.fit_predict(key, {**params, "n_neighbors": max(1, len(rows) // 2)}, fold, rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x, target)
            return model.predict(fold.x_test) if self.task == "regression" else model.predict_proba(fold.x_test)

    def run(
        self,
        key: str,
        params: dict,
        max_rows: int | None = None,
        n_folds: int | None = None,
        stop_if: Callable[[int, float], bool] | None = None,
    ) -> dict:
        """Score one configuration. Returns fold scores and out-of-fold predictions."""
        started = time.perf_counter()
        width = None if self.task == "regression" else int(self.y.max()) + 1
        oof = np.full(len(self.y) if width is None else (len(self.y), width), np.nan)
        scores: list[float] = []
        for index, fold in enumerate(self.folds[:n_folds]):
            rows = None
            if max_rows and len(fold.train) > max_rows:
                rows = self._subset(fold, max_rows)
            prediction = self.fit_predict(key, params, fold, rows)
            oof[fold.test] = prediction
            scores.append(score(self.task, self.y[fold.test], self.restore(prediction)))
            if stop_if and stop_if(index, float(np.mean(scores))):
                break
        return {
            "key": key,
            "params": params,
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "oof": oof,
            "seconds": time.perf_counter() - started,
        }

    def _subset(self, fold: Fold, size: int) -> np.ndarray:
        rng = np.random.default_rng(SEED)
        if self.task == "regression":
            return np.sort(rng.choice(len(fold.train), size, replace=False))
        # Keep class shares, with at least 5 rows of each class.
        y = self.y[fold.train]
        picks = []
        for label in np.unique(y):
            members = np.flatnonzero(y == label)
            take = min(len(members), max(5, round(size * len(members) / len(y))))
            picks.append(rng.choice(members, take, replace=False))
        return np.sort(np.concatenate(picks))


def race(evaluator: Evaluator, keys: list[str], emit: Callable) -> tuple[list[dict], list[dict]]:
    """Successive halving: score everyone on few rows, then keep the better half as the rows grow."""
    n = min(len(f.train) for f in evaluator.folds)
    rungs = [r for r in (500, 2500) if r < n * 0.6] + [None]
    history: list[dict] = []
    alive = list(keys)
    results: list[dict] = []
    for level, size in enumerate(rungs):
        results = []
        for key in alive:
            result = evaluator.run(key, default_params(key, evaluator.task), max_rows=size, n_folds=3 if size else None)
            results.append(result)
            entry = {
                "round": level + 1,
                "rounds": len(rungs),
                "rows": size or n,
                "model": key,
                "label": LABELS[key],
                "score": result["mean"],
                "std": result["std"],
                "seconds": result["seconds"],
            }
            history.append(entry)
            emit("race", **entry)
        results.sort(key=lambda r: -r["mean"])
        if size is not None:
            alive = [r["key"] for r in results[: max(3, (len(alive) + 1) // 2)]]
            for entry in history:
                if entry["round"] == level + 1:
                    entry["kept"] = entry["model"] in alive
    return results, history


def _suggest(trial: Any, name: str, spec: Any) -> Any:
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)
    kind, low, high, log = spec
    if kind == "int":
        return trial.suggest_int(name, low, high, log=log)
    return trial.suggest_float(name, low, high, log=log)


class RandomTrial:
    """Stand-in for an Optuna trial when Optuna is not installed."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def suggest_categorical(self, _name, choices):
        return choices[int(self.rng.integers(len(choices)))]

    def suggest_float(self, _name, low, high, log=False):
        value = np.exp(self.rng.uniform(np.log(low), np.log(high))) if log else self.rng.uniform(low, high)
        return float(value)

    def suggest_int(self, name, low, high, log=False):
        return int(round(self.suggest_float(name, low, high, log)))


def tune(
    evaluator: Evaluator, start: dict, trials: int, deadline: float, emit: Callable
) -> tuple[dict, list[dict], str]:
    """Bayesian search (Optuna's TPE) around one finalist, abandoning weak settings after the first folds."""
    key, best = start["key"], start
    space = dict(SPACES[family(key)])
    if "n_neighbors" in space:
        smallest = min(len(f.train) for f in evaluator.folds)
        space["n_neighbors"] = ("int", 3, max(4, min(60, smallest // 4)), True)
    history = [
        {
            "trial": 0,
            "score": start["mean"],
            "best": start["mean"],
            "params": {k: start["params"].get(k) for k in space},
        }
    ]
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.ERROR)
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=min(8, max(3, trials // 3))),
        )
        seed = {k: v for k, v in start["params"].items() if k in space}
        if len(seed) == len(space):
            study.enqueue_trial(seed)
        method = "Optuna TPE"
    except ImportError:
        study, rng, method = None, np.random.default_rng(SEED), "random search"
    for number in range(1, trials + 1):
        if time.perf_counter() > deadline:
            break
        trial = study.ask() if study else RandomTrial(rng)
        params = {**start["params"], **{name: _round(_suggest(trial, name, spec)) for name, spec in space.items()}}
        floor = best["mean"] - max(0.01, 2 * best["std"] / np.sqrt(len(best["scores"])))
        result = evaluator.run(key, params, stop_if=lambda index, mean, floor=floor: index >= 1 and mean < floor)
        complete = len(result["scores"]) == len(evaluator.folds)
        if study:
            study.tell(trial, result["mean"])
        if complete and result["mean"] > best["mean"]:
            best = result
        entry = {
            "trial": number,
            "score": result["mean"],
            "best": best["mean"],
            "pruned": not complete,
            "params": {k: params.get(k) for k in space},
        }
        history.append(entry)
        emit("tune", model=key, label=LABELS[key], trials=trials, **entry)
    return best, history, method


def _round(value: Any) -> Any:
    return float(f"{value:.4g}") if isinstance(value, float) else value


def blend(evaluator: Evaluator, results: list[dict], max_members: int = 4) -> dict | None:
    """Greedy ensemble selection (Caruana et al., 2004) on out-of-fold predictions."""
    pool = results[:max_members]
    if len(pool) < 2:
        return None

    def scores_of(oof: np.ndarray) -> list[float]:
        return [score(evaluator.task, evaluator.y[f.test], evaluator.restore(oof[f.test])) for f in evaluator.folds]

    counts = np.zeros(len(pool), dtype=int)
    counts[0] = 1
    total, best = pool[0]["oof"].copy(), pool[0]["mean"]
    for step in range(2, 9):
        options = [float(np.mean(scores_of((total + r["oof"]) / step))) for r in pool]
        choice = int(np.argmax(options))
        if options[choice] <= best + 1e-5:
            break
        best = options[choice]
        counts[choice] += 1
        total = total + pool[choice]["oof"]
    if (counts > 0).sum() < 2:
        return None
    oof = total / counts.sum()
    fold_scores = scores_of(oof)
    members = [
        {"key": r["key"], "params": r["params"], "weight": int(c)} for r, c in zip(pool, counts, strict=True) if c
    ]
    return {
        "members": members,
        "scores": fold_scores,
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores)),
        "oof": oof,
    }


def learning_curve(evaluator: Evaluator, key: str, params: dict) -> list[dict]:
    """Would more rows help? Score the winner on growing shares of the training data."""
    n = min(len(f.train) for f in evaluator.folds)
    points = []
    for share in (0.2, 0.4, 0.7):
        size = int(n * share)
        if size >= 40:
            result = evaluator.run(key, params, max_rows=size, n_folds=3)
            points.append({"rows": size, "score": result["mean"], "std": result["std"]})
    return points
