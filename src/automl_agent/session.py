"""A session holds one table, everything decided about it, and the trained model."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from . import explain, trust
from .cluster import find_groups
from .codegen import load_source, model_source, pipeline_source
from .data import read_table
from .evaluate import best_threshold, evaluate, verdict
from .planner import Decision, Settings, build_plan, prepare_target, propose_features, with_features
from .profile import profile
from .search import BUDGETS, LABELS, SIMPLE, Evaluator, blend, candidates, default_params, learning_curve, race, tune
from .util import SEED, AgentError, fmt, is_numeric, jsonable


def _silent(_event: str, **_data: Any) -> None:
    pass


class Session:
    """The public API. Every method returns plain JSON-ready data."""

    def __init__(self) -> None:
        self.frame: pd.DataFrame | None = None
        self.source: bytes | None = None
        self.load_report: dict = {}
        self.profile_result: dict = {}
        self.target: str | None = None
        self.settings = Settings()
        self.result: dict | None = None
        self.recipe: dict | None = None
        self.code: dict[str, Any] = {}
        self.pipeline: Any = None
        self.history: list[dict] = []

    def __getstate__(self) -> dict:
        # Functions created from generated source cannot be pickled. The source can, so it is rerun on load.
        return {**self.__dict__, "code": {}}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self.result:
            self.code = load_source(self.result["code"])

    # ---- data -----------------------------------------------------------------

    def load(self, source: Any, name: str = "data.csv", max_rows: int = 200_000) -> dict:
        frame, report = read_table(source, name, max_rows)
        self.__init__()  # type: ignore[misc]  # a new table is a new session
        self.frame = frame
        self.source = bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else None
        self.load_report = report.to_dict()
        self.profile_result = jsonable(profile(frame, report.rows_total))
        suggestions = self.profile_result["target_suggestions"]
        self.target = suggestions[0]["name"] if suggestions else None
        return self.overview()

    def _need_data(self) -> pd.DataFrame:
        if self.frame is None:
            raise AgentError("Load a table first.")
        return self.frame

    def _need_model(self) -> dict:
        if self.result is None or self.pipeline is None:
            raise AgentError("There is no trained model yet. Say 'train' to build one.")
        return self.result

    def overview(self) -> dict:
        frame = self._need_data()
        return {
            "load": self.load_report,
            "profile": self.profile_result,
            "target": self.target,
            "preview": {
                "columns": list(frame.columns),
                "rows": jsonable(frame.head(12).to_numpy(dtype=object).tolist()),
            },
            "settings": self.settings_view(),
        }

    def settings_view(self) -> dict:
        return {
            "target": self.target,
            "drop": self.settings.drop,
            "keep": self.settings.keep,
            "task": self.settings.task,
            "time_column": self.settings.time_column,
            "formulas": [{"name": f["name"], "formula": f["formula"]} for f in self.settings.formulas],
        }

    def set_target(self, column: str) -> dict:
        if column not in self._need_data().columns:
            raise AgentError(f"There is no column called '{column}'.")
        self.target = column
        self.settings.task = None
        return self.settings_view()

    # ---- training -------------------------------------------------------------

    def train(self, budget: str = "quick", emit: Callable | None = None) -> dict:
        """Run the whole workflow. `emit(event, **data)` receives live progress and may raise to cancel."""
        emit = emit or _silent
        frame = self._need_data()
        if not self.target:
            raise AgentError("Choose the column to predict first.")
        if budget not in BUDGETS:
            raise AgentError(f"Budget must be one of: {', '.join(BUDGETS)}.")
        plan = BUDGETS[budget]
        started = time.perf_counter()
        decisions: list[Decision] = []

        def record(items: list[Decision]) -> None:
            for item in items:
                decisions.append(item)
                emit("decision", **jsonable(item.to_dict()))

        emit("stage", name="clean", text="Cleaning and setting test rows aside")
        rows, y, info, notes = prepare_target(frame, self.target, self.settings)
        record(notes)
        train_index, test_index, note = self._split(rows, y, info["task"])
        record([note])
        train, test = rows.iloc[train_index].reset_index(drop=True), rows.iloc[test_index].reset_index(drop=True)
        y_train, y_test = y[train_index], y[test_index]
        recipe, notes = build_plan(train, y_train, info, self.settings)
        record(notes)

        ordered = self.settings.time_column is not None

        def evaluator_for(candidate: dict, folds: int) -> Evaluator:
            code = load_source(pipeline_source(candidate))
            return Evaluator(
                code["prepare"](train),
                y_train,
                info["task"],
                code["make_preprocessor"],
                folds,
                info["log_target"],
                ordered,
            )

        emit("stage", name="features", text="Looking for new features")
        if self.settings.engineer:
            recipe, note = self._engineer(train, y_train, recipe, evaluator_for)
            if note:
                record([note])

        emit("stage", name="race", text="Racing model families")
        folds = plan["folds"] if len(train) >= 150 else 5
        evaluator = evaluator_for(recipe, folds)
        finalists, race_history = race(evaluator, candidates(info["task"], len(train)), emit)
        record(
            [
                Decision(
                    "models",
                    f"{LABELS[finalists[0]['key']]} leads the race",
                    f"{len({h['model'] for h in race_history})} model families were scored with {len(evaluator.folds)}-fold cross-validation. "
                    f"The best default scored {fmt(finalists[0]['mean'])}.",
                    "good",
                )
            ]
        )

        emit("stage", name="tune", text="Tuning the finalists")
        deadline = time.perf_counter() + plan["seconds"]
        tuned, tune_history, method = [], [], ""
        for position, finalist in enumerate(finalists[:2]):
            limit = time.perf_counter() + (deadline - time.perf_counter()) / (2 - position)
            best, history, method = tune(evaluator, finalist, plan["trials"] // 2, limit, emit)
            tuned.append(best)
            tune_history.append({"model": finalist["key"], "label": LABELS[finalist["key"]], "history": history})
        results = sorted(tuned + finalists[2:], key=lambda r: -r["mean"])
        gain = results[0]["mean"] - finalists[0]["mean"]
        record(
            [
                Decision(
                    "models",
                    f"Tuned {LABELS[tuned[0]['key']]} and {LABELS[tuned[1]['key']]}"
                    if len(tuned) > 1
                    else "Tuned the leader",
                    f"{sum(len(t['history']) - 1 for t in tune_history)} settings tried with {method}, which "
                    f"{'raised the cross-validated score by ' + fmt(gain, 4) if gain > 1e-4 else 'found nothing better than the defaults'}.",
                    "good" if gain > 1e-4 else "info",
                )
            ]
        )

        final: dict = {
            "members": [{"key": results[0]["key"], "params": results[0]["params"], "weight": 1}],
            **{k: results[0][k] for k in ("scores", "mean", "std", "oof")},
        }
        mixed = blend(evaluator, results)
        if mixed:
            names = " + ".join(f"{m['weight']}× {LABELS[m['key']]}" for m in mixed["members"])
            better = mixed["mean"] - final["mean"]
            # Blend weights are picked on the same folds that score them, so ask for a clear margin.
            steady = np.mean(np.array(mixed["scores"]) > np.array(results[0]["scores"])) > 0.5
            if better > 0.002 and steady:
                final = mixed
                record(
                    [
                        Decision(
                            "models",
                            "Blended the finalists",
                            f"{names} scored {fmt(better, 4)} higher than the best single model.",
                            "good",
                        )
                    ]
                )
            else:
                record(
                    [
                        Decision(
                            "models",
                            "Kept a single model",
                            f"Blending ({names}) gained only {fmt(max(better, 0), 4)}, not worth the extra complexity.",
                        )
                    ]
                )
        simple = next((r for r in results if r["key"] in SIMPLE), None)
        spread = final["std"] / np.sqrt(len(final["scores"]))
        if simple and final["members"][0]["key"] not in SIMPLE and final["mean"] - simple["mean"] <= spread:
            record(
                [
                    Decision(
                        "models",
                        f"{LABELS[simple['key']]} is nearly as good",
                        f"It scored {fmt(simple['mean'])} against {fmt(final['mean'])}, within one standard error. If you need a formula you can "
                        "write on paper, choose it.",
                    )
                ]
            )

        emit("stage", name="test", text="Opening the test set, once")
        members = [{**m, "params": jsonable(m["params"])} for m in final["members"]]
        source = pipeline_source(recipe) + "\n\n" + model_source({"members": members}, info["task"], info["log_target"])
        self.code, self.recipe = load_source(source), recipe
        self.pipeline = make_pipeline(self.code["make_preprocessor"](), self.code["make_model"]())
        self.pipeline.fit(self.code["prepare"](train), y_train)
        self.train_rows, self.test_rows, self.y_train, self.y_test = train, test, y_train, y_test
        self.info = info
        self.threshold = None
        seen = np.isfinite(final["oof"]) if final["oof"].ndim == 1 else np.isfinite(final["oof"][:, 0])
        oof, y_seen = evaluator.restore(final["oof"][seen]), y_train[seen]
        if info["task"] == "binary":
            self.threshold = best_threshold(y_seen, oof[:, 1])
            record(
                [
                    Decision(
                        "models",
                        f"Set the decision threshold to {self.threshold:.2f}",
                        "This cut-off gave the best balance of precision and recall (F1) on out-of-fold predictions. Change it below if one mistake costs more than the other.",
                    )
                ]
            )
        self.test_prediction = self.predict_raw(test)
        score = evaluate(info["task"], y_test, self.test_prediction, y_train, self.threshold, info["classes"])
        score["share"] = len(test) / len(rows)
        self.conformal = trust.conformal_check(
            info["task"], y_test, self.test_prediction, trust.conformal_fit(info["task"], y_seen, oof)
        )
        self.conformal["test_rows"] = len(test)

        emit("stage", name="explain", text="Explaining the model")
        inputs = recipe["inputs"]
        importance = explain.permutation_importance(self.predict_raw, test, y_test, inputs, info["task"])
        ranked = [i["column"] for i in importance]
        curve = learning_curve(evaluator, final["members"][0]["key"], final["members"][0]["params"])
        curve.append({"rows": min(len(f.train) for f in evaluator.folds), "score": final["mean"], "std": final["std"]})
        leaderboard = [
            {
                "model": r["key"],
                "label": LABELS[r["key"]],
                "score": r["mean"],
                "std": r["std"],
                "scores": r["scores"],
                "params": r["params"],
                "tuned": r["key"] in {t["key"] for t in tuned},
            }
            for r in results
        ]
        early = {h["model"]: h for h in race_history if not h.get("kept", True)}
        leaderboard += [
            {"model": h["model"], "label": h["label"], "score": h["score"], "std": h["std"], "stopped_at": h["rows"]}
            for h in sorted(early.values(), key=lambda h: -h["score"])
        ]
        final_verdict = verdict(score, self.target, y_test)
        blocked = [d.column for d in decisions if d.level == "critical"]
        self.result = jsonable(
            {
                "target": self.target,
                "task": info["task"],
                "classes": info["classes"],
                "positive": info["positive"],
                "budget": budget,
                "counts": info.get("counts"),
                "rows": {"train": len(train), "test": len(test)},
                "verdict": final_verdict,
                "evaluation": score,
                "model": {
                    "label": " + ".join(LABELS[m["key"]] for m in members),
                    "members": [{**m, "label": LABELS[m["key"]]} for m in members],
                    "cv": final["mean"],
                    "cv_std": final["std"],
                    "cv_scores": final["scores"],
                },
                "leaderboard": leaderboard,
                "race": race_history,
                "tuning": tune_history,
                "tuner": method,
                "decisions": [d.to_dict() for d in decisions],
                "blocked": blocked,
                "inputs": inputs,
                "features": [{"name": f["name"], "code": f["code"], "source": f["source"]} for f in recipe["features"]],
                "importance": importance,
                "shap": self._beeswarm(ranked[:10]),
                "dependence": [explain.partial_dependence(self.value, train, c) for c in ranked[:6]],
                "conformal": self.conformal,
                "learning_curve": curve,
                "stress": trust.stress_test(self.predict_raw, test, y_test, inputs, info["task"]),
                "code": source,
                "form": self._form(ranked),
                "seconds": time.perf_counter() - started,
            }
        )
        self.result["next_steps"] = self._next_steps()
        self.history.append(
            {
                "run": len(self.history) + 1,
                "target": self.target,
                "score": self.result["evaluation"]["score"],
                "low": self.result["evaluation"]["low"],
                "high": self.result["evaluation"]["high"],
                "metric": self.result["evaluation"]["metric"],
                "cv": self.result["model"]["cv"],
                "model": self.result["model"]["label"],
                "budget": budget,
                "inputs": len(inputs),
                "settings": self.settings_view(),
                "verdict": final_verdict["level"],
            }
        )
        self.result["runs"] = self.history
        emit("done", seconds=self.result["seconds"])
        return self.result

    def _split(self, rows: pd.DataFrame, y: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray, Decision]:
        share = 0.25 if len(rows) < 400 else 0.2
        self.test_share = share
        if self.settings.time_column:
            when = pd.to_datetime(rows[self.settings.time_column], errors="coerce", format="mixed")
            order = np.argsort(when.to_numpy(), kind="stable")
            cut = int(len(rows) * (1 - share))
            train, test = order[:cut], order[cut:]
            if task != "regression" and set(np.unique(y[train])) != set(np.unique(y)):
                raise AgentError(
                    "Some outcomes only appear in the most recent rows, so a split by time cannot be used here."
                )
            return (
                train,
                test,
                Decision(
                    "clean",
                    f"Set aside the latest {len(test):,} rows as the final exam",
                    f"Rows are ordered by {self.settings.time_column}, so the model is tested on the future, as in real use.",
                    "good",
                ),
            )
        train, test = train_test_split(
            np.arange(len(rows)), test_size=share, random_state=SEED, stratify=None if task == "regression" else y
        )
        return (
            train,
            test,
            Decision(
                "clean",
                f"Set aside {len(test):,} rows as the final exam",
                "They are not looked at while cleaning, choosing or tuning. They are scored exactly once, at the end.",
                "good",
            ),
        )

    def _engineer(
        self, train: pd.DataFrame, y: np.ndarray, recipe: dict, evaluator_for: Callable
    ) -> tuple[dict, Decision | None]:
        ideas = propose_features(train, y, recipe)
        if not ideas:
            return recipe, Decision(
                "features",
                "No new features added",
                "No ratio, product or difference of two columns beat both of its parents.",
            )
        # Boosted trees need a few hundred rows to be a fair judge.
        keys = " ".join(candidates(recipe["task"], len(train)))
        judge = next(
            k
            for k in (("lightgbm", "hist_gradient_boosting") if len(train) >= 500 else ("random_forest",))
            if k in keys
        )
        judge += "_regressor" if recipe["task"] == "regression" else "_classifier"
        params = default_params(judge, recipe["task"])
        richer = with_features(recipe, ideas)
        old = evaluator_for(recipe, 5).run(judge, params, max_rows=4000)["scores"]
        new = evaluator_for(richer, 5).run(judge, params, max_rows=4000)["scores"]
        lift = np.array(new) - np.array(old)
        before, after = float(np.mean(old)), float(np.mean(new))
        # Same folds, so compare fold by fold: the gain must clear its own standard error.
        clear = lift.mean() > max(0.002, lift.std(ddof=1) / np.sqrt(len(lift)))
        names = ", ".join(i["name"] for i in ideas)
        evidence = {"before": before, "after": after}
        if clear and after > (0.02 if recipe["task"] == "regression" else 0.52):
            return richer, Decision(
                "features",
                f"Built {len(ideas)} new feature{'s' if len(ideas) > 1 else ''}",
                f"{names}. Cross-validated score rose from {fmt(before)} to {fmt(after)}.",
                "good",
                evidence,
            )
        return recipe, Decision(
            "features",
            f"Tested {len(ideas)} new feature{'s' if len(ideas) > 1 else ''} and rejected {'them' if len(ideas) > 1 else 'it'}",
            f"{names} looked promising alone but did not clearly improve the whole model ({fmt(before)} before, {fmt(after)} after).",
            "info",
            evidence,
        )

    def _next_steps(self) -> list[str]:
        """Prescriptive intelligence: what to do now, from this run's evidence."""
        r = self.result or {}
        steps = []
        if r["verdict"]["level"] == "none":
            return [
                f"Ask what is really known before {self.target} happens, and collect that.",
                "Check that rows are joined correctly. A scrambled join looks exactly like this.",
            ]
        for decision in r["decisions"]:
            if decision["question"] and decision["level"] in {"warning", "critical"}:
                steps.append(decision["question"] + ".")
        curve = r["learning_curve"]
        if len(curve) >= 3:
            rise = curve[-1]["score"] - curve[-2]["score"]
            if rise > 0.01:
                steps.append(
                    f"Collect more rows. The score was still rising (+{fmt(rise)}) at the largest training size."
                )
            else:
                steps.append("More rows of the same kind will help little. Better columns would help more.")
        top = [i["column"] for i in r["importance"][:2] if i["importance"] > 0]
        if top:
            steps.append(
                f"Put effort into the quality of {' and '.join(top)}. The model leans on {'them' if len(top) > 1 else 'it'} most."
            )
        gap = r["evaluation"].get("calibration", {}).get("error", 0) if r["task"] == "binary" else 0
        if gap > 0.06:
            steps.append(f"Treat probabilities as rankings. They are off by {fmt(100 * gap, 1)} points on average.")
        return steps

    def use_one_thread(self) -> None:
        """For servers: many small requests run faster side by side than each one spreading over every core."""
        waiting = [self.pipeline[-1]]
        while waiting:
            model = waiting.pop()
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1
            waiting += list(getattr(model, "estimators_", [])) if hasattr(model, "weights") else []
            if hasattr(model, "regressor_"):
                waiting.append(model.regressor_)

    # ---- prediction -----------------------------------------------------------

    def predict_raw(self, rows: pd.DataFrame) -> np.ndarray:
        """Probabilities (rows × classes) or predicted numbers, from raw columns."""
        table = self.code["prepare"](rows)
        return self.pipeline.predict(table) if self.info["task"] == "regression" else self.pipeline.predict_proba(table)

    def value(self, rows: pd.DataFrame) -> np.ndarray:
        """One number per row to explain: the probability of the focus class, or the prediction."""
        output = self.predict_raw(rows)
        return output if output.ndim == 1 else output[:, self.focus if hasattr(self, "focus") else -1]

    def _align(self, records: list[dict] | pd.DataFrame) -> pd.DataFrame:
        """Shape new data like the training table. Unknown columns are ignored, absent ones become gaps."""
        fresh = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        table = {}
        for column in self.recipe["inputs"]:
            old = self.train_rows[column]
            values = fresh[column] if column in fresh.columns else pd.Series([None] * len(fresh), index=fresh.index)
            if is_numeric(old):
                converted = pd.to_numeric(values.replace("", None), errors="coerce").astype("float64")
                bad = values.notna() & (values.astype(str).str.strip() != "") & converted.isna()
                if bad.any():
                    raise AgentError(f"'{column}' must be a number, but got '{values[bad].iloc[0]}'.")
                table[column] = converted
            elif pd.api.types.is_bool_dtype(old):
                table[column] = values.map(lambda v: {"true": True, "false": False}.get(str(v).strip().lower()))
            else:
                table[column] = values.astype("object").where(values.notna() & (values.astype(str) != ""), None)
        return pd.DataFrame(table).reset_index(drop=True)

    def predict(self, records: list[dict] | pd.DataFrame) -> dict:
        self._need_model()
        rows = self._align(records)
        if not len(rows):
            raise AgentError("Send at least one row.")
        output, q = self.predict_raw(rows), self.conformal["quantile"]
        if self.info["task"] == "regression":
            items = [{"prediction": v, "low": v - q, "high": v + q} for v in output]
        else:
            classes = self.info["classes"]
            items = []
            for row in output:
                pick = int(row[1] >= self.threshold) if self.threshold is not None else int(row.argmax())
                likely = [classes[i] for i in np.argsort(-row) if row[i] >= 1 - q]
                items.append(
                    {
                        "prediction": classes[pick],
                        "probabilities": dict(zip(classes, row, strict=True)),
                        "plausible": likely,
                    }
                )
        return jsonable({"task": self.info["task"], "level": self.conformal["level"], "predictions": items})

    def predict_file(self, source: Any, name: str = "new.csv") -> dict:
        """Predict every row of a new file. Returns the same table with the answers added, as CSV text.

        If the file also holds the real outcomes, they are not shown to the model. They are used
        afterwards to report how often it was right.
        """
        self._need_model()
        limit = 500_000
        fresh, report = read_table(source, name, max_rows=limit, min_rows=1)
        if report.sampled:
            raise AgentError(f"Predict at most {limit:,} rows at a time.")
        inputs, target, task = self.recipe["inputs"], self.info["target"], self.info["task"]
        absent = [c for c in inputs if c not in fresh.columns]
        if len(absent) == len(inputs):
            raise AgentError(f"This file has none of the columns the model needs: {', '.join(inputs[:8])}.")
        rows = self._align(fresh)
        output = np.concatenate([self.predict_raw(rows.iloc[i : i + 20_000]) for i in range(0, len(rows), 20_000)])
        table, q = fresh.copy(), self.conformal["quantile"]
        notes = [f"The file has no column called {c}, so it was treated as missing in every row." for c in absent]
        if task == "regression":
            answer = output
            table[f"predicted_{target}"], table["low"], table["high"] = output, output - q, output + q
        else:
            classes = self.info["classes"]
            code = (output[:, 1] >= self.threshold).astype(int) if self.threshold is not None else output.argmax(1)
            answer = np.array(classes, dtype=object)[code]
            table[f"predicted_{target}"] = answer
            for i, label in enumerate(classes):
                table[f"chance_of_{label}"] = output[:, i].round(4)
            table["needs_a_person"] = (output >= 1 - q).sum(axis=1) != 1
        if len(fresh) >= 100:
            moved = [
                c["column"]
                for c in trust.drift(self.train_rows, rows, inputs)["columns"]
                if c["level"] == "high" and c["column"] not in absent
            ]
            if moved:
                notes.append(
                    f"{', '.join(moved[:5])} looks very different from the training data, so trust these predictions less."
                )
        result: dict = {
            "name": name,
            "rows": len(fresh),
            "task": task,
            "target": target,
            "notes": notes,
            "columns": list(table.columns),
        }
        # New columns first, so that the preview shows the answers without scrolling.
        order = [c for c in table.columns if c not in fresh.columns] + [c for c in inputs if c in fresh.columns][:6]
        result["preview"] = {"columns": order, "rows": table[order].head(10).to_numpy(dtype=object).tolist()}
        if task == "regression":
            result["summary"] = {"mean": output.mean(), "min": output.min(), "max": output.max()}
        else:
            result["summary"] = {c: int((answer == c).sum()) for c in self.info["classes"]}
            result["unsure"] = int(table["needs_a_person"].sum())
        result["check"] = self._check(fresh, answer, output)
        result["csv"] = table.to_csv(index=False)
        return jsonable(result)

    def _check(self, fresh: pd.DataFrame, answer: np.ndarray, output: np.ndarray) -> dict | None:
        """Compare predictions with real outcomes, when the new file happens to hold them."""
        target, q = self.info["target"], self.conformal["quantile"]
        if target not in fresh.columns or fresh[target].notna().sum() < 5:
            return None
        if self.info["task"] == "regression":
            real = pd.to_numeric(fresh[target], errors="coerce").to_numpy(dtype="float64")
            known = np.isfinite(real)
            if known.sum() < 5:
                return None
            real, guess = real[known], output[known]
            return {
                "rows": int(known.sum()),
                "average_error": np.abs(real - guess).mean(),
                "guessing_error": np.abs(real - self.y_train.mean()).mean(),
                "in_range": (np.abs(real - guess) <= q).mean(),
            }
        real = fresh[target]
        if is_numeric(real):
            real = real.map(lambda v: v if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v))
        real = real.astype("string").str.strip()
        known = real.isin(self.info["classes"]).to_numpy(dtype=bool)
        if known.sum() < 5:
            return None
        real, guess = real[known].to_numpy(dtype=object), answer[known]
        common = self.info["classes"][int(np.bincount(self.y_train).argmax())]
        found = [float((guess[real == c] == c).mean()) for c in self.info["classes"] if (real == c).any()]
        return {
            "rows": int(known.sum()),
            "accuracy": float((real == guess).mean()),
            "guessing": float((real == common).mean()),
            "balanced": float(np.mean(found)),
        }

    def example_file(self) -> str:
        """Ten test rows without the outcome, as a pattern for a file of new rows."""
        self._need_model()
        return self.test_rows[self.recipe["inputs"]].head(10).to_csv(index=False)

    def _form(self, ranked: list[str]) -> list[dict]:
        """Fields for the what-if form, most important first, filled from a typical test row."""
        fields = []
        row = self.test_rows.iloc[0]
        for column in ranked:
            series = self.train_rows[column].dropna()
            field: dict = {"name": column, "value": row[column]}
            if is_numeric(series):
                field |= {
                    "kind": "number",
                    "min": series.min(),
                    "max": series.max(),
                    "low": series.quantile(0.02),
                    "high": series.quantile(0.98),
                    "integer": bool(np.allclose(series.astype("float64"), np.round(series.astype("float64")))),
                }
            elif series.nunique() <= 40:
                field |= {"kind": "choice", "options": [str(v) for v in series.value_counts().index]}
            else:
                field["kind"] = "text"
            fields.append(field)
        return fields

    # ---- explanation ----------------------------------------------------------

    def _background(self, size: int) -> pd.DataFrame:
        return self.train_rows.sample(min(size, len(self.train_rows)), random_state=SEED).reset_index(drop=True)

    def _beeswarm(self, columns: list[str], rows: int = 60) -> dict:
        """Shapley values for a sample of test rows, for the overview chart."""
        if self.info["task"] == "multiclass":
            self.focus = int(np.argmax(np.bincount(self.y_train)))
        sample = self.test_rows.sample(min(rows, len(self.test_rows)), random_state=SEED).reset_index(drop=True)
        background = self._background(12)
        inputs = self.recipe["inputs"]
        found = [
            explain.shapley(self.value, sample.iloc[[i]], background, inputs, permutations=1, seed=SEED + i)["values"]
            for i in range(len(sample))
        ]
        values = np.array(found)
        points = {}
        for column in columns:
            raw = sample[column]
            rank = raw.astype("float64").rank(pct=True) if is_numeric(raw) else pd.Series([None] * len(raw))
            points[column] = {"shap": values[:, inputs.index(column)], "rank": rank, "raw": raw}
        focus = self.info["classes"][self.focus if hasattr(self, "focus") else -1] if self.info["classes"] else None
        return {"columns": points, "focus": focus}

    def _row(self, row: int | dict) -> pd.DataFrame:
        if isinstance(row, dict):
            return self._align([row])
        if not 0 <= int(row) < len(self.test_rows):
            raise AgentError(f"Test rows are numbered 0 to {len(self.test_rows) - 1}.")
        return self.test_rows.iloc[[int(row)]].reset_index(drop=True)

    def explain_row(self, row: int | dict = 0) -> dict:
        """Which columns pushed this prediction up or down, and by how much."""
        self._need_model()
        one = self._row(row)
        output = self.predict_raw(one)
        if output.ndim == 2:
            self.focus = 1 if self.info["task"] == "binary" else int(output[0].argmax())
        inputs = self.recipe["inputs"]
        found = explain.shapley(self.value, one, self._background(25), inputs)
        parts = [
            {"column": c, "value": one[c].iloc[0], "contribution": v, "error": e}
            for c, v, e in zip(inputs, found["values"], found["error"], strict=True)
        ]
        parts.sort(key=lambda p: -abs(p["contribution"]))
        actual = None
        if not isinstance(row, dict):
            actual = (
                self.y_test[int(row)]
                if self.info["task"] == "regression"
                else self.info["classes"][self.y_test[int(row)]]
            )
        return jsonable(
            {
                "row": None if isinstance(row, dict) else int(row),
                "base": found["base"],
                "value": found["prediction"],
                "focus": self.info["classes"][self.focus] if self.info["classes"] else None,
                "parts": parts,
                "actual": actual,
                "prediction": self.predict(one)["predictions"][0],
                "record": one.iloc[0].to_dict(),
            }
        )

    def counterfactual(self, row: int | dict = 0) -> dict:
        self._need_model()
        if self.info["task"] != "binary":
            raise AgentError("Finding what would flip a decision works for yes/no outcomes.")
        self.focus = 1
        ranked = [i["column"] for i in self.result["importance"]][:10]
        found = explain.counterfactual(self.value, self._row(row), self.train_rows, ranked, self.threshold)
        classes = self.info["classes"]
        return jsonable(
            {
                **found,
                "from_class": classes[int(found["start"] >= self.threshold)],
                "to_class": classes[int(found["start"] < self.threshold)],
                "positive": classes[1],
            }
        )

    def interesting_rows(self) -> dict:
        """Test rows worth opening first: the surest, the least sure and the worst misses."""
        self._need_model()
        p, y = self.test_prediction, self.y_test
        if self.info["task"] == "regression":
            error = np.abs(p - y)
            return jsonable(
                {
                    "highest": int(p.argmax()),
                    "lowest": int(p.argmin()),
                    "worst miss": int(error.argmax()),
                    "best hit": int(error.argmin()),
                }
            )
        true = p[np.arange(len(y)), y]
        ordered = np.sort(p, axis=1)
        return jsonable(
            {
                "surest correct": int(true.argmax()),
                "worst miss": int(true.argmin()),
                "least sure": int((ordered[:, -1] - ordered[:, -2]).argmin()),
            }
        )

    # ---- trust ----------------------------------------------------------------

    def fairness(self, column: str) -> dict:
        self._need_model()
        if column not in self.test_rows.columns:
            raise AgentError(f"There is no column called '{column}'.")
        return jsonable(
            trust.fairness(self.test_rows, column, self.y_test, self.test_prediction, self.info["task"], self.threshold)
        )

    def drift(self, source: Any, name: str = "new.csv") -> dict:
        self._need_model()
        fresh, _ = read_table(source, name)
        found = trust.drift(self.train_rows, fresh, self.recipe["inputs"])
        rows = self._align(fresh)
        before, after = self.value(self.test_rows), self.value(rows.head(5000))
        found["prediction_before"], found["prediction_now"] = float(before.mean()), float(after.mean())
        return jsonable({**found, "name": name})

    def groups(self) -> dict:
        return jsonable(find_groups(self._need_data(), self.settings))

    # ---- output ---------------------------------------------------------------

    def export(self) -> dict[str, bytes]:
        from .export import build_files

        self._need_model()
        return build_files(self)

    def verify_export(self) -> dict:
        from .export import verify

        self._need_model()
        return jsonable(verify(self))

    def ask(self, text: str, emit: Callable | None = None) -> dict:
        from .agent import answer

        return answer(self, text, emit)
