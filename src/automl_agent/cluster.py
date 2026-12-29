"""Grouping rows when there is no outcome to predict."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .codegen import load_source, pipeline_source
from .planner import Settings, empty_recipe
from .profile import role_of, to_number
from .util import SEED, AgentError, fmt


def find_groups(frame: pd.DataFrame, settings: Settings, max_groups: int = 8) -> dict:
    """k-means, with the number of groups chosen by silhouette and checked by refitting on resampled rows."""
    recipe = empty_recipe()
    for column in frame.columns:
        role = role_of(frame[column])
        if column in settings.drop or role in {"id", "constant", "text", "datetime"}:
            continue
        if role in {"numeric", "number_text", "boolean"}:
            recipe["numeric"].append(column)
            if role != "numeric":
                recipe["to_number" if role == "number_text" else "boolean"].append(column)
        elif frame[column].nunique() <= 25:
            recipe["categorical"].append(column)
    names = recipe["numeric"] + recipe["categorical"]
    if len(names) < 2:
        raise AgentError("Finding groups needs at least two usable columns.")
    rows = frame if len(frame) <= 5000 else frame.sample(5000, random_state=SEED)
    rows = rows.reset_index(drop=True)
    code = load_source(pipeline_source(recipe))
    x = np.asarray(code["make_preprocessor"]().fit_transform(code["prepare"](rows)), dtype="float64")
    tries = []
    for k in range(2, min(max_groups, len(rows) // 10) + 1):
        labels = KMeans(k, n_init=5, random_state=SEED).fit_predict(x)
        tries.append(
            {"k": k, "silhouette": float(silhouette_score(x, labels, sample_size=min(2000, len(x)), random_state=SEED))}
        )
    best = max(tries, key=lambda t: t["silhouette"])["k"]
    labels = KMeans(best, n_init=10, random_state=SEED).fit_predict(x)
    rng, agreement = np.random.default_rng(SEED), []
    for _ in range(5):
        picks = rng.choice(len(x), int(0.8 * len(x)), replace=False)
        agreement.append(
            adjusted_rand_score(labels, KMeans(best, n_init=5, random_state=SEED).fit(x[picks]).predict(x))
        )
    stability = float(np.mean(agreement))
    plane = PCA(2, random_state=SEED).fit(x)
    spots = plane.transform(x)
    order = np.argsort(-np.bincount(labels))
    renumber = {old: new for new, old in enumerate(order)}
    labels = np.array([renumber[v] for v in labels])
    groups = []
    for g in range(best):
        inside, traits = labels == g, []
        for column in recipe["numeric"]:
            values = to_number(rows[column]) if column in recipe["to_number"] else rows[column].astype("float64")
            effect = (values[inside].mean() - values.mean()) / (values.std() or 1)
            traits.append(
                (
                    abs(effect),
                    f"{'high' if effect > 0 else 'low'} {column} ({fmt(values[inside].mean(), 1)} against {fmt(values.mean(), 1)} overall)",
                )
            )
        for column in recipe["categorical"]:
            share, overall = (
                rows[column][inside].value_counts(normalize=True),
                rows[column].value_counts(normalize=True),
            )
            lift = (share - overall.reindex(share.index)).sort_values()
            if len(lift):
                traits.append(
                    (
                        float(lift.iloc[-1]) * 2,
                        f"{column} is {lift.index[-1]} for {share[lift.index[-1]]:.0%} ({overall[lift.index[-1]]:.0%} overall)",
                    )
                )
        traits.sort(key=lambda t: -t[0])
        groups.append(
            {
                "group": g + 1,
                "rows": int(inside.sum()),
                "share": float(inside.mean()),
                "traits": [t[1] for t in traits[:3] if t[0] > 0.3],
            }
        )
    show = rng.permutation(len(rows))[:600]
    return {
        "k": best,
        "tries": tries,
        "stability": stability,
        "groups": groups,
        "columns": names,
        "explained": float(plane.explained_variance_ratio_.sum()),
        "points": {"x": spots[show, 0], "y": spots[show, 1], "group": labels[show] + 1},
    }
