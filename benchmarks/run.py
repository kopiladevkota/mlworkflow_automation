"""Compare AutoML Agent with three alternatives on rows none of them ever sees.

Protocol: each table is split 75/25 with several seeds. Every system gets only the
75% and must do its own validation inside it. The 25% is used here, once, to score.
FLAML gets the same wall-clock time that AutoML Agent used on that split.

    python benchmarks/run.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import datasets as bundled
from sklearn.compose import make_column_transformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from automl_agent import Session
from automl_agent.search import score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent.parent / "datasets"


def tables():
    def table(name, target, drop=()):
        return pd.read_csv(ROOT / name).drop(columns=list(drop)).drop_duplicates().dropna(subset=[target]).reset_index(drop=True), target

    def built_in(loader):
        frame = loader(as_frame=True).frame.copy()
        return frame.drop_duplicates().reset_index(drop=True), "target"

    return {
        "Titanic survival": table("titanic.csv", "survived", ["alive"]),
        "Bank marketing (5,000 rows)": table("bank_marketing_5000.csv", "y"),
        "Bank marketing, no call duration": table("bank_marketing_5000.csv", "y", ["duration"]),
        "Breast cancer": built_in(bundled.load_breast_cancer),
        "Wine cultivars": built_in(bundled.load_wine),
        "Diabetes progression": built_in(bundled.load_diabetes),
        "Diamond price (4,000 rows)": table("diamonds_4000.csv", "price"),
        "Car fuel economy": table("mpg.csv", "mpg", ["name"]),
        "Restaurant tips": table("tips.csv", "tip"),
    }


def kind(y):
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
        return "regression"
    return "binary" if y.nunique() == 2 else "multiclass"


def agent(train, test, target, task, _seconds):
    session = Session()
    session.load(train.to_csv(index=False).encode(), "train.csv")
    session.set_target(target)
    result = session.train("quick")
    return session.predict_raw(session._align(test)), result["evaluation"]["score"], session.info["classes"]


def forest(train, test, target, task, _seconds):
    """A sensible five-line baseline: impute, one-hot encode, random forest."""
    x, y = train.drop(columns=target), train[target]
    numeric = x.select_dtypes("number").columns
    prepare = make_column_transformer((SimpleImputer(strategy="median"), numeric),
                                      (OneHotEncoder(handle_unknown="ignore"), x.columns.difference(numeric)))
    model = make_pipeline(prepare, (RandomForestRegressor if task == "regression" else RandomForestClassifier)(300, random_state=0, n_jobs=-1))
    model.fit(x, y if task == "regression" else y.astype(str))
    test = test.drop(columns=target)
    return (model.predict(test) if task == "regression" else model.predict_proba(test)), None, None if task == "regression" else list(model.classes_)


def version_one(train, test, target, task, _seconds):
    """The first version of this project (backend/ml/auto_ml.py): category codes, scaling before the split,
    and the better of two models picked on the same rows that give the reported score."""
    y = train[target] if task == "regression" else train[target].astype(str)
    classes = None if task == "regression" else sorted(y.unique())
    codes = y.to_numpy() if task == "regression" else y.map({c: i for i, c in enumerate(classes)}).to_numpy()
    # The original recomputed codes per file and could not score new rows. Shared codes are used here, in its favour.
    both = pd.concat([train, test]).drop(columns=target)
    for column in both.select_dtypes(exclude="number"):
        both[column] = both[column].astype("category").cat.codes
    x_train, x_test = both.iloc[: len(train)], both.iloc[len(train):]
    middle = x_train.median()
    x_train, x_test = x_train.fillna(middle), x_test.fillna(middle)
    scaler = RobustScaler().fit(x_train)
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    a, b, ya, yb = train_test_split(x_train, codes, test_size=0.2, random_state=42, stratify=None if task == "regression" else codes)
    if task == "regression":
        models = [RandomForestRegressor(200, max_depth=10, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1),
                  GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42)]
    else:
        models = [RandomForestClassifier(200, max_depth=10, min_samples_split=5, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1),
                  GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42)]
    best = max((m.fit(a, ya) for m in models), key=lambda m: m.score(b, yb))
    predict = best.predict if task == "regression" else best.predict_proba
    return predict(x_test), score(task, yb, predict(b)), classes


def flaml(train, test, target, task, seconds):
    from flaml import AutoML

    model = AutoML()
    y = train[target] if task == "regression" else train[target].astype(str)
    metric = {"regression": "r2", "binary": "roc_auc", "multiclass": "roc_auc_ovr"}[task]
    model.fit(train.drop(columns=target), y, task="regression" if task == "regression" else "classification", metric=metric,
              time_budget=max(5, seconds), seed=0, verbose=0, estimator_list=["lgbm", "rf", "xgboost", "extra_tree", "lrl1"] if task != "regression" else ["lgbm", "rf", "xgboost", "extra_tree"])
    test = test.drop(columns=target)
    return (model.predict(test) if task == "regression" else model.predict_proba(test)), None, None if task == "regression" else [str(c) for c in model.classes_]


SYSTEMS = {"AutoML Agent": agent, "FLAML": flaml, "Random forest": forest, "Version 1": version_one}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results.json"))
    args = parser.parse_args()
    rows = []
    for name, (frame, target) in tables().items():
        task = kind(frame[target])
        for seed in range(args.seeds):
            train, test = train_test_split(frame, test_size=0.25, random_state=seed, stratify=None if task == "regression" else frame[target])
            train, test = train.reset_index(drop=True), test.reset_index(drop=True)
            seconds = 0.0
            for system, run in SYSTEMS.items():
                started = time.perf_counter()
                try:
                    prediction, claimed, classes = run(train, test, target, task, seconds)
                    y = test[target].to_numpy(float) if task == "regression" else test[target].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
                    value, error = score(task, y, np.asarray(prediction)), None
                except Exception as problem:  # noqa: BLE001 - a crash is a result too
                    value, claimed, error = None, None, f"{type(problem).__name__}: {problem}"[:200]
                took = time.perf_counter() - started
                seconds = took if system == "AutoML Agent" else seconds
                rows.append({"table": name, "task": task, "rows": len(frame), "seed": seed, "system": system, "score": value, "claimed": claimed, "seconds": took, "error": error})
                print(f"{name:<34} {seed} {system:<14} {value if value is None else round(value, 4)} claimed={claimed and round(claimed, 4)} {took:.1f}s {error or ''}", flush=True)
                Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
