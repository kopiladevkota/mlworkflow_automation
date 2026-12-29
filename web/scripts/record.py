"""Record real engine runs, so visitors see complete results before the 42 MB Python runtime has loaded.

    python web/scripts/record.py

Nothing is written by hand: every number on the site's sample pages comes from this script's output.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from automl_agent import Session
from automl_agent.agent import tool_schemas
from automl_agent.export import train_script

ROOT = Path(__file__).parents[2]
OUT = ROOT / "web/public"

DEMOS = [
    ("titanic", "titanic.csv", "survived", ["sex", "embarked", "age"], []),
    ("bank", "bank_marketing_5000.csv", "y", ["marital", "education", "age"], []),
    ("penguins", "penguins.csv", "species", ["island", "sex"], []),
    ("sales", "sales_data.csv", "monthly_sales", ["store_size"], []),
]
QUESTIONS = {
    "titanic": [
        "What is in this data?",
        "Average fare by class",
        "Survived rate by sex",
        "Why did you block alive?",
        "Which columns matter most?",
        "What would flip row 3?",
        "Would more data help?",
    ],
    "bank": [
        "What is in this data?",
        "y rate by job",
        "Why did you change pdays?",
        "Is it fair across age?",
        "How sure are you?",
        "What should I do next?",
    ],
    "penguins": [
        "What is in this data?",
        "Average body_mass_g by species",
        "Find groups",
        "Which columns matter most?",
        "Compare the models",
    ],
    "sales": [
        "What is in this data?",
        "How good is the model?",
        "Which columns matter most?",
        "What should I do next?",
    ],
}


def predict_unseen(file, target):
    """Hide a fifth of the rows from a fresh session, train on the rest, then predict the hidden rows."""
    frame = pd.read_csv(ROOT / "datasets" / file).drop_duplicates().dropna(subset=[target])
    numeric = pd.api.types.is_numeric_dtype(frame[target]) and frame[target].nunique() > 15
    old, new = train_test_split(frame, test_size=0.2, random_state=7, stratify=None if numeric else frame[target])
    session = Session()
    session.load(old.to_csv(index=False).encode(), file)
    session.set_target(target)
    session.train("quick")
    found = session.predict_file(new.to_csv(index=False).encode(), f"hidden_{file}")
    return {**found, "csv": ""}


def main():
    (OUT / "demos").mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for key, file, target, groups, _ in DEMOS:
        shutil.copy(ROOT / "datasets" / file, OUT / "data" / file)
        session = Session()
        session.load((ROOT / "datasets" / file).read_bytes(), file)
        overview = session.overview()
        session.set_target(target)
        events = []
        result = session.train("quick", lambda event, log=events, **data: log.append({"event": event, "data": data}))
        rows = {name: session.explain_row(row) for name, row in session.interesting_rows().items()}
        rows["row 3"] = session.explain_row(3)
        demo = {
            "key": key,
            "file": file,
            "overview": {**overview, "target": target, "settings": session.settings_view()},
            "result": result,
            "rows": rows,
            "fairness": {g: session.fairness(g) for g in groups},
            "script": train_script(session),
            "verify": session.verify_export(),
            "predicted": predict_unseen(file, target),
            "example": session.example_file(),
            "chat": [{"question": q, "answer": session.ask(q)} for q in QUESTIONS[key]],
        }
        if result["task"] == "binary":
            demo["flips"] = {name: session.counterfactual(found["row"]) for name, found in rows.items()}
        if key == "titanic":
            # Every test passenger, for the picture on the home page
            demo_rows = [
                {"p": round(float(p[1]), 4), "y": int(y), "age": None if a != a else a, "sex": s, "pclass": int(c)}
                for p, y, a, s, c in zip(
                    session.test_prediction,
                    session.y_test,
                    session.test_rows["age"],
                    session.test_rows["sex"],
                    session.test_rows["pclass"],
                    strict=True,
                )
            ]
            (OUT / "demos/hero.json").write_text(
                json.dumps({"threshold": session.threshold, "score": result["evaluation"]["score"], "rows": demo_rows})
            )
        (OUT / f"demos/{key}.json").write_text(json.dumps(demo, allow_nan=False, separators=(",", ":")))
        print(key, result["verdict"]["title"], f"{(OUT / f'demos/{key}.json').stat().st_size / 1024:.0f} KB")
    (OUT / "demos/tools.json").write_text(json.dumps(tool_schemas()))


if __name__ == "__main__":
    main()
