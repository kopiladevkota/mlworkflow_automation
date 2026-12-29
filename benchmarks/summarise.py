"""Turn benchmarks/results.json into the website's table and docs/BENCHMARKS.md."""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SYSTEMS = ["AutoML Agent", "FLAML", "Random forest", "Version 1"]
METRIC = {"binary": "ROC AUC", "multiclass": "ROC AUC", "regression": "R²"}


def main():
    runs = pd.DataFrame(json.loads((HERE / "results.json").read_text()))
    seeds = int(runs["seed"].nunique())
    scores = runs.pivot_table(index="table", columns="system", values="score", sort=False)[SYSTEMS]
    spread = runs.pivot_table(index="table", columns="system", values="score", aggfunc="std", sort=False)[SYSTEMS]
    # Rank inside each split, then average, so that every split counts once. Ties within 0.002 share a rank.
    ranks = (runs.assign(near=(runs["score"] / 0.002).round()).groupby(["table", "seed"])["near"].rank(ascending=False, method="average"))
    rank = ranks.groupby(runs["system"]).mean()
    info = runs.groupby("table", sort=False).first()
    tables = []
    for name, row in scores.iterrows():
        tables.append({"name": name, "rows": int(info.loc[name, "rows"]), "metric": METRIC[info.loc[name, "task"]],
                       "scores": {s: None if pd.isna(row[s]) else float(row[s]) for s in SYSTEMS}, "best": [s for s in SYSTEMS if row[s] >= row.max() - 0.002]})
    agent, flaml = scores["AutoML Agent"], scores["FLAML"]
    ahead, behind = int((agent > flaml + 0.002).sum()), int((agent < flaml - 0.002).sum())
    level = len(scores) - ahead - behind
    claimed = runs.dropna(subset=["claimed"]).assign(gap=lambda d: d["claimed"] - d["score"])
    gap = claimed.groupby("system")["gap"].mean()
    gap_abs = claimed.groupby("system")["gap"].apply(lambda g: g.abs().mean())
    order = rank.sort_values().index[0]
    headline = "How it compares with other tools"
    reading = (f"Against FLAML the agent is ahead on {ahead}, level on {level} and behind on {behind}. These are small tables and {seeds} splits, so read small gaps as ties. "
               f"The claim here is similar accuracy with full transparency, not a new record.")
    site = {"headline": headline, "reading": reading, "seeds": seeds, "tables": tables, "wins": {s: float(rank[s]) for s in SYSTEMS}}
    (HERE.parent / "web/src/benchmark.json").write_text(json.dumps(site, indent=1, ensure_ascii=False))

    lines = ["# Benchmark", "", "Run it yourself: `pip install 'flaml[automl]' && python benchmarks/run.py --seeds 3 && python benchmarks/summarise.py`", "",
             f"Each table is split 75/25 with {seeds} seeds. A tool sees only the 75% and does its own validation inside it. The 25% gives the score below (mean ± standard deviation). "
             "FLAML gets the wall-clock time that AutoML Agent used on that split, on the same 2-core machine.", "",
             "| Table | Rows | Measure | " + " | ".join(SYSTEMS) + " |", "|---|---|---|" + "---|" * len(SYSTEMS)]
    for t in tables:
        cells = [f"{'**' if s in t['best'] else ''}{t['scores'][s]:.3f}{'**' if s in t['best'] else ''} ± {spread.loc[t['name'], s]:.3f}" if t["scores"][s] is not None else "failed" for s in SYSTEMS]
        lines.append(f"| {t['name']} | {t['rows']:,} | {t['metric']} | " + " | ".join(cells) + " |")
    lines += ["| **Average rank** | | lower is better | " + " | ".join(f"{rank[s]:.2f}" for s in SYSTEMS) + " |", "", reading, "",
              f"Best average rank: {order}.", "", "## Does the reported score hold up?", "",
              "AutoML Agent and version 1 both report a score of their own. This compares that claim with the score on the outer 25%.", "",
              "| System | Average gap (claimed − real) | Average absolute gap |", "|---|---|---|"]
    lines += [f"| {s} | {gap[s]:+.4f} | {gap_abs[s]:.4f} |" for s in ("AutoML Agent", "Version 1")]
    lines += ["", "## Limits", "", "- AutoML Agent holds back 20 to 25% of the training rows for its own final exam and does not refit on them, so it trains on fewer rows than FLAML and the random forest here.",
              "- Version 1 could not score new rows with text columns at all. Shared category codes are used here in its favour.",
              "- No table is larger than 5,000 rows, and most are easy, well-known tables.", "- On restaurant tips (243 noisy rows) the agent loses clearly to a plain random forest. Refitting on all rows does not fix that.",
              "- Average rank over few tables is noisy. No significance is claimed.", ""]
    failed = runs[runs["error"].notna()]
    if len(failed):
        lines += ["## Failures", ""] + [f"- {r.table}, seed {r.seed}, {r.system}: {r.error}" for r in failed.itertuples()] + [""]
    (HERE.parent / "docs").mkdir(exist_ok=True)
    (HERE.parent / "docs/BENCHMARKS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
