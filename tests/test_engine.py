import ast
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from conftest import DATA, csv
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from automl_agent import Session
from automl_agent.codegen import load_source, model_source, pipeline_source
from automl_agent.data import read_table
from automl_agent.explain import shapley
from automl_agent.expressions import compile_formula
from automl_agent.profile import pair_strength, role_of, to_number
from automl_agent.search import Evaluator
from automl_agent.util import AgentError


def titles(session):
    return " | ".join(d["title"] for d in session.result["decisions"])


# ---- reading ----


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_delimiters(sep):
    frame = pd.DataFrame({"a": range(30), "b, c": ["x;y"] * 30})
    read, report = read_table(frame.to_csv(index=False, sep=sep).encode(), "t.csv")
    assert report.delimiter == sep and read.shape == (30, 2)


def test_streaming_sample_is_uniform_and_bounded():
    data = csv(pd.DataFrame({"i": range(60_000), "v": 1.5}))
    read, report = read_table(data, "t.csv", max_rows=3000, chunk_rows=7000)
    assert report.sampled and report.rows_total == 60_000 and len(read) == 3000 and read["i"].is_unique
    counts = np.histogram(read["i"], 6, (0, 60_000))[0]
    assert counts.min() > 400 and counts.max() < 600


def test_bad_files_get_clear_messages():
    for data in (b"", b"a\n1\n", b"a,b\n1,2\n"):
        with pytest.raises(AgentError):
            read_table(data, "t.csv")


def test_latin1_and_index_column():
    frame = pd.DataFrame({"city": ["Zürich", "Malmö"] * 20, "n": range(40)})
    read, _ = read_table(frame.to_csv().encode("latin-1"), "t.csv")
    assert list(read.columns) == ["city", "n"] and read["city"][0] == "Zürich"


def test_roles_and_numbers():
    assert to_number(pd.Series(["$1,200", "45%", "(300)", "abc"])).tolist()[:3] == [1200, 45, -300]
    assert role_of(pd.Series([f"${v:,}" for v in range(1000, 1200)], name="fee")) == "number_text"
    assert role_of(pd.Series(range(1, 101), name="customer_id")) == "id"
    assert role_of(pd.Series(["2024-01-05", "2024-02-06"] * 40, name="when")) == "datetime"


def test_association_ignores_noise():
    rng = np.random.default_rng(0)
    many = pd.Series(rng.integers(0, 40, 500).astype(str))
    assert pair_strength(many, pd.Series(rng.normal(size=500))) < 0.25
    x = pd.Series(rng.normal(size=500))
    assert pair_strength(x, 2 * x + 1) == pytest.approx(1)


# ---- decisions ----


def test_leak_is_blocked(titanic):
    assert titanic.result["blocked"] == ["alive"]
    assert "alive" not in titanic.result["inputs"] and "class" not in titanic.result["inputs"]


def test_messy_table(houses):
    text = titles(houses)
    for phrase in (
        "Dropped note",
        "Converted tax to numbers",
        "spelling variants in city",
        "Read -1 in building_age",
        "Split sold into",
    ):
        assert phrase in text
    assert houses.result["evaluation"]["score"] > 0.8


def test_noise_is_reported_as_noise():
    for file in ("churn_data.csv", "sales_data.csv"):
        session = Session()
        session.load((DATA / file).read_bytes(), file)
        assert session.train("quick")["verdict"]["level"] == "none", file


def test_multiclass(penguins):
    assert penguins.result["task"] == "multiclass" and penguins.result["evaluation"]["score"] > 0.98


def test_test_rows_never_reach_the_plan():
    """Change the held-out rows wildly. Nothing learned may move."""
    frame = pd.read_csv(DATA / "titanic.csv").drop_duplicates().drop(columns="alive").reset_index(drop=True)
    first = Session()
    first.load(csv(frame), "t.csv")
    first.set_target("survived")
    first.train("quick")
    from sklearn.model_selection import train_test_split

    _, test = train_test_split(
        np.arange(len(frame)), test_size=first.test_share, random_state=42, stratify=frame["survived"]
    )
    frame.loc[test, "fare"] = 1e6 + np.arange(len(test))
    second = Session()
    second.load(csv(frame), "t.csv")
    second.set_target("survived")
    second.train("quick")
    assert first.result["code"] == second.result["code"]
    assert first.result["model"]["cv"] == second.result["model"]["cv"]


def test_cached_folds_match_plain_cross_validation(titanic):
    """The speed trick (preprocess once per fold) must equal refitting the whole pipeline."""
    code = load_source(pipeline_source(titanic.recipe))
    table = code["prepare"](titanic.train_rows)
    evaluator = Evaluator(table, titanic.y_train, "binary", code["make_preprocessor"], 5, False)
    mine = evaluator.run("logistic", {"C": 1.0, "max_iter": 1000})["scores"]
    model = load_source(
        model_source({"members": [{"key": "logistic", "params": {"C": 1.0, "max_iter": 1000}, "weight": 1}]}, "binary")
    )["make_model"]()
    folds = [(f.train, f.test) for f in evaluator.folds]
    assert mine == pytest.approx(
        cross_val_score(
            make_pipeline(code["make_preprocessor"](), model), table, titanic.y_train, cv=folds, scoring="roc_auc"
        )
    )


def test_time_split(houses):
    session = Session()
    session.load(houses.source, "houses.csv")
    session.set_target("price")
    session.ask("test on the latest rows by sold")
    session.train("quick")
    assert session.train_rows["sold"].max() < session.test_rows["sold"].min()
    assert session.verify_export()["match"]


# ---- explanations ----


def test_shapley_matches_exact_values():
    """For a small model the exact Shapley values can be computed with the shap library."""
    shap = pytest.importorskip("shap")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    function = lambda x: np.asarray(x)[:, 0] * 2 + np.asarray(x)[:, 1] * np.asarray(x)[:, 2] - np.asarray(x)[:, 3] ** 2  # noqa: E731
    background, row = frame.iloc[:20], frame.iloc[[40]]
    mine = shapley(function, row, background, list("abcd"), permutations=200)
    exact = shap.explainers.Exact(function, shap.maskers.Independent(background.to_numpy(), max_samples=20))(
        row.to_numpy()
    )
    assert mine["values"] == pytest.approx(exact.values[0], abs=0.02)


def test_contributions_add_up(titanic):
    found = titanic.explain_row(4)
    assert found["base"] + sum(p["contribution"] for p in found["parts"]) == pytest.approx(found["value"], abs=1e-9)


def test_counterfactual_really_flips(titanic):
    row = titanic.interesting_rows()["least sure"]
    found = titanic.counterfactual(row)
    assert found["found"]
    record = {**titanic.test_rows.iloc[row].to_dict(), **{c["column"]: c["to"] for c in found["changes"]}}
    assert titanic.predict([record])["predictions"][0]["prediction"] == found["to_class"]


# ---- trust ----


def test_conformal_coverage(houses, titanic):
    for session in (houses, titanic):
        assert session.result["conformal"]["coverage"] > 0.8


def test_fairness_and_drift(titanic):
    found = titanic.fairness("sex")
    assert {g["group"] for g in found["groups"]} == {"male", "female"} and found["flag"]
    same = titanic.drift(titanic.source, "same.csv")
    assert same["drifted"] == 0
    moved = titanic.frame.assign(fare=titanic.frame["fare"] * 5 + 200)
    assert titanic.drift(csv(moved), "moved.csv")["columns"][0]["column"] == "fare"


# ---- output ----


def test_exported_script_reproduces_the_score_in_a_clean_process(titanic, penguins, houses, tmp_path):
    for session in (titanic, penguins, houses):
        name = session.load_report["name"]
        (tmp_path / name).write_bytes(session.source)
        (tmp_path / "train.py").write_bytes(session.export()["train.py"])
        run = subprocess.run(
            [sys.executable, "-I", "train.py", name], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        assert float(run.stdout.split(":")[1]) == pytest.approx(session.result["evaluation"]["score"], abs=1e-6)


def test_every_exported_file_is_valid(titanic, tmp_path):
    files = titanic.export()
    for name, content in files.items():
        if name.endswith(".py"):
            ast.parse(content)
    book = json.loads(files["notebook.ipynb"])
    space: dict = {}
    (tmp_path / "titanic.csv").write_bytes(titanic.source)
    code = "\n\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
    import os

    before = os.getcwd()
    os.chdir(tmp_path)
    try:
        exec(compile(code, "notebook", "exec"), space)
    finally:
        os.chdir(before)
    assert space["score"] == pytest.approx(titanic.result["evaluation"]["score"], abs=1e-6)


def test_exported_service(titanic, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    for name, content in titanic.export().items():
        if name.startswith("service/"):
            (tmp_path / name.split("/")[1]).write_bytes(content)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    space: dict = {}
    exec((tmp_path / "app.py").read_text(), space)
    client = TestClient(space["app"])
    row = titanic.explain_row(0)["record"]
    answer = client.post("/predict", json=[row, {}]).json()
    assert answer[0]["probability"] == pytest.approx(titanic.predict([row])["predictions"][0]["probabilities"]["1"])
    assert client.post("/predict", json=[{"age": "old"}]).status_code == 422
    sys.modules.pop("pipeline", None)


def test_result_is_plain_json(titanic, houses, penguins):
    for session in (titanic, houses, penguins):
        json.dumps(session.result, allow_nan=False)


def test_hostile_names_stay_text():
    """Column names and values end up inside generated code, so they must never break out of their quotes."""
    rng = np.random.default_rng(0)
    bad = "x'] = 1; import os; os.environ['HACKED'] = '1'  #\"\"\"\n\\"
    frame = pd.DataFrame({bad: rng.normal(size=200), "g'\"\\": rng.choice(["a'b", 'c"""d', "\\n"], 200)})
    frame["target"] = (frame[bad] > 0).map({True: "it's", False: '"""no'})
    frame.loc[::15, "target"] = "it's"
    session = Session()
    session.load(csv(frame), "t.csv")
    session.set_target("target")
    session.train("quick")
    assert session.verify_export()["match"]
    import os

    assert "HACKED" not in os.environ
    for name, content in session.export().items():
        if name.endswith(".py"):
            ast.parse(content)


# ---- formulas and chat ----


def test_formula_language():
    code, used = compile_formula("fare / (sibsp + parch + 1)", ["fare", "sibsp", "parch"])
    assert used == ["fare", "sibsp", "parch"] and code == "safe_divide(df['fare'], ((df['sibsp'] + df['parch']) + 1))"
    for attack in (
        "__import__('os').system('ls')",
        "fare.__class__",
        "[x for x in fare]",
        "fare ** 99",
        "lambda: fare",
        "open('x')",
        "5",
    ):
        with pytest.raises(AgentError):
            compile_formula(attack, ["fare"])


@pytest.mark.parametrize(
    ("question", "tool", "args"),
    [
        ("What is in this data?", "overview", {}),
        ("average fare by class", "query", {"aggregate": "mean", "column": "fare", "by": "class"}),
        ("how many rows where age > 60 and sex is male", "query", {"aggregate": "count"}),
        ("averge fare by embarked", "query", {"aggregate": "mean", "column": "fare", "by": "embarked"}),
        ("survived rate by sex", "query", {"aggregate": "mean", "column": "survived", "by": "sex"}),
        ("why did you drop alive?", "why", {}),
        ("Which columns matter most?", "importance", {}),
        ("explain row 7", "explain_row", {"row": 7}),
        ("what would flip row 7", "flip_decision", {"row": 7}),
        ("is it fair across sex?", "fairness", {"column": "sex"}),
        ("drop age", "drop_column", {"column": "age"}),
        ("use alive", "keep_column", {"column": "alive"}),
        ("predict fare", "set_target", {"column": "fare"}),
        ("train a model", "train", {"budget": "quick"}),
        ("retrain", "train", {"budget": "quick"}),
        ("would more data help?", "more_data", {}),
        ("create feature family = sibsp + parch", "add_feature", {"name": "family", "formula": "sibsp + parch"}),
        ("how does age affect it", "effect_of", {"column": "age"}),
        ("show me the code", "show_code", {}),
        ("how good is the model?", "results", {}),
        ("find groups", "find_groups", {}),
        ("missing values?", "missing_values", {}),
        ("how sure are you", "uncertainty", {}),
        ("compare the models", "compare_models", {}),
        ("what should I do next?", "next_steps", {}),
    ],
)
def test_questions_reach_the_right_tool(titanic, question, tool, args):
    from automl_agent.agent import plan_question

    name, found = plan_question(titanic, question)
    assert name == tool and args.items() <= found.items()


def test_answers_are_correct(titanic):
    frame = titanic.frame
    text = titanic.ask("how many rows where age > 60 and sex is male")["text"]
    assert text.startswith(f"{int(((frame['age'] > 60) & (frame['sex'] == 'male')).sum())} rows")
    items = titanic.ask("average fare by class")["blocks"][0]["items"]
    assert {i["label"]: i["value"] for i in items} == pytest.approx(frame.groupby("class")["fare"].mean().to_dict())
    assert titanic.ask("make me a sandwich").get("error")


class FakeLLM:
    """Plays back a tool call, then an answer, like a chat-completions endpoint."""

    model = "fake"

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_llm_loop_and_fallback(titanic):
    from automl_agent.llm import ask_llm

    call = {
        "id": "1",
        "type": "function",
        "function": {"name": "query", "arguments": '{"aggregate":"mean","column":"fare"}'},
    }
    bad = {"id": "2", "type": "function", "function": {"name": "delete_everything", "arguments": "{}"}}
    llm = FakeLLM({"content": None, "tool_calls": [call, bad]}, {"content": "The average fare is 32.2."})
    reply = ask_llm(titanic, "what does a ticket cost?", llm)
    assert reply["text"] == "The average fare is 32.2." and reply["trace"][0]["tool"] == "query"
    tool_messages = [m["content"] for m in llm.seen[1] if m["role"] == "tool"]
    assert "32.2" in tool_messages[0] and tool_messages[1].startswith("Error")
    fallback = ask_llm(titanic, "average fare", FakeLLM(TimeoutError()))
    assert "32.2" in fallback["text"] and "built-in planner" in fallback["note"]


def test_saved_session_still_works(titanic):
    import pickle

    copy = pickle.loads(pickle.dumps(titanic))
    row = [titanic.explain_row(0)["record"]]
    chances = [s.predict(row)["predictions"][0]["probabilities"]["1"] for s in (copy, titanic)]
    assert chances[0] == pytest.approx(chances[1])


def test_groups():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 0], [0, 10]])[rng.integers(0, 3, 300)]
    session = Session()
    session.load(csv(pd.DataFrame(centres + rng.normal(size=(300, 2)), columns=["a", "b"])), "t.csv")
    found = session.groups()
    assert found["k"] == 3 and found["stability"] > 0.95


def test_command_line(tmp_path, capsys):
    from automl_agent.cli import main

    assert main([str(DATA / "insurance_50.csv"), "-t", "charges", "-o", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out/train.py").exists() and "R²" in capsys.readouterr().out
    assert main([str(DATA / "insurance_50.csv"), "-t", "nope"]) == 1


def test_langchain_tools(titanic):
    pytest.importorskip("langchain_core")
    from automl_agent.langchain import langchain_tools

    tools = {t.name: t for t in langchain_tools(titanic)}
    assert "32.2" in tools["query"].invoke({"aggregate": "mean", "column": "fare"})
    assert tools["describe_column"].invoke({"column": "nope"}).startswith("Error")


@pytest.fixture(scope="module")
def unseen():
    """Train without a fifth of the passengers, who then play the part of new data."""
    frame = pd.read_csv(DATA / "titanic.csv").drop_duplicates().drop(columns="alive").sample(frac=1, random_state=7)
    new, old = frame.iloc[:150], frame.iloc[150:]
    session = Session()
    session.load(csv(old), "old.csv")
    session.set_target("survived")
    session.train("quick")
    return session, new


def test_new_file_is_predicted_and_checked(unseen):
    session, new = unseen
    found = session.predict_file(csv(new), "new.csv")
    assert found["check"]["accuracy"] > found["check"]["guessing"] + 0.1
    assert not found["notes"]  # rows from the same source must not be called different
    blind = session.predict_file(csv(new.drop(columns="survived")), "new.csv")
    assert blind["check"] is None
    import io

    a, b = (pd.read_csv(io.StringIO(f["csv"])) for f in (found, blind))
    assert len(a) == len(new) and a["predicted_survived"].equals(
        b["predicted_survived"]
    )  # the outcome never influences the answer


def test_new_file_edge_cases(unseen):
    session, new = unseen
    assert session.predict_file(csv(new.head(1)), "one.csv")["rows"] == 1
    assert "no column called sex" in session.predict_file(csv(new.drop(columns="sex")), "n.csv")["notes"][0]
    strange = new.head(3).assign(embarked="Mars", age=None)
    assert session.predict_file(csv(strange), "n.csv")["rows"] == 3
    with pytest.raises(AgentError, match="none of the columns"):
        session.predict_file(b"a,b\n1,2\n", "n.csv")


def test_new_rows_for_numbers_and_many_classes(houses, penguins):
    found = houses.predict_file(houses.source, "houses.csv")
    assert found["check"]["average_error"] < found["check"]["guessing_error"] / 2 and found["check"]["in_range"] > 0.8
    assert penguins.predict_file(penguins.source, "p.csv")["check"]["accuracy"] > 0.95


def test_exported_predict_script(unseen, penguins, houses, tmp_path):
    for number, (session, data) in enumerate(
        [(unseen[0], csv(unseen[1])), (penguins, penguins.source), (houses, houses.source)]
    ):
        folder = tmp_path / str(number)
        for name, content in session.export().items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(content)
        (folder / "in.csv").write_bytes(data)
        subprocess.run([sys.executable, "predict.py", "in.csv", "out.csv"], cwd=folder, check=True, capture_output=True)
        import io

        column = f"predicted_{session.target}"
        mine, theirs = (
            pd.read_csv(io.StringIO(session.predict_file(data, "in.csv")["csv"])),
            pd.read_csv(folder / "out.csv"),
        )
        assert (
            (mine[column] == theirs[column]).all()
            if mine[column].dtype == object or mine[column].dtype.kind not in "f"
            else np.allclose(mine[column], theirs[column])
        )
