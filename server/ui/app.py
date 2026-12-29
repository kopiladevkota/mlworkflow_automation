"""Streamlit interface for the server edition. It talks to the API only, and holds no data of its own.

streamlit run server/ui/app.py
"""

from __future__ import annotations

import json
import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
PINK, BLUE = "#d81e5b", "#2f6fde"
st.set_page_config("AutoML Agent", "🤖", layout="wide")


def api(method: str, path: str, timeout: float = 60, **options):
    headers = {"Authorization": f"Bearer {st.session_state.token}"} if "token" in st.session_state else {}
    try:
        reply = httpx.request(method, API + path, headers=headers, timeout=timeout, **options)
    except httpx.TransportError:
        st.error(f"The API at {API} cannot be reached.")
        st.stop()
    if reply.status_code == 401 and "refresh" in st.session_state and "auth" not in path:
        fresh = httpx.post(API + "/v1/auth/refresh", json={"refresh_token": st.session_state.refresh})
        if fresh.status_code == 200:
            st.session_state.token = fresh.json()["access_token"]
            return api(method, path, timeout, **options)
        st.session_state.clear()
        st.rerun()
    if reply.status_code >= 400:
        detail = (
            reply.json().get("detail", "The request failed.")
            if "json" in reply.headers.get("content-type", "")
            else "The request failed."
        )
        st.error(detail if isinstance(detail, str) else "Please check what you entered.")
        return None
    return reply


def footer() -> None:
    st.divider()
    st.caption("Developed by Kopila Devkota")


def sign_in() -> None:
    st.title("AutoML Agent")
    st.write("AutoML that shows its work. Sign in to load a table.")
    with st.form("account"):
        email, password = (
            st.text_input("Email"),
            st.text_input("Password", type="password", help="At least 10 characters"),
        )
        left, right = st.columns(2)
        old, new = left.form_submit_button("Sign in", type="primary"), right.form_submit_button("Create an account")
    if old or new:
        reply = (
            api("POST", "/v1/auth/token", data={"username": email, "password": password})
            if old
            else api("POST", "/v1/auth/register", json={"email": email, "password": password})
        )
        if reply:
            tokens = reply.json()
            st.session_state.token, st.session_state.refresh = tokens["access_token"], tokens["refresh_token"]
            st.rerun()
    footer()
    st.stop()


def bars(items: list[dict], title: str = "") -> go.Figure:
    items = items[:12][::-1]
    figure = go.Figure(
        go.Bar(x=[i["value"] for i in items], y=[i["label"] for i in items], orientation="h", marker_color=PINK)
    )
    figure.update_layout(
        title=title,
        height=90 + 30 * len(items),
        margin={"l": 0, "r": 10, "t": 40 if title else 10, "b": 10},
        yaxis_type="category",
    )
    return figure


def curve(x, y, x_title: str, diagonal: bool = False) -> go.Figure:
    figure = go.Figure(
        go.Scatter(x=x, y=y, mode="lines+markers" if len(x) < 30 else "lines", line_color=PINK, showlegend=False)
    )
    if diagonal:
        figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "gray"})
    figure.update_layout(height=300, margin={"l": 0, "r": 10, "t": 10, "b": 10}, xaxis_title=x_title)
    return figure


def draw(block: dict, key: str) -> None:
    kind = block["type"]
    if kind == "bars":
        st.plotly_chart(bars(block["items"], block["title"]), key=key)
    elif kind == "table":
        st.dataframe(pd.DataFrame(block["rows"], columns=block["columns"]), hide_index=True)
    elif kind == "code":
        st.code(block["code"], "python")
    elif kind in {"list", "suggestions"}:
        st.markdown("\n".join(f"- {i}" for i in block["items"]))
    elif kind in {"decisions", "issues"}:
        for item in block["items"]:
            st.markdown(f"**{item['title']}.** {item.get('reason') or item.get('detail')}")
    elif kind == "shap":
        st.plotly_chart(
            bars(
                [{"label": f"{p['column']} = {p['value']}", "value": p["contribution"]} for p in block["parts"]],
                "Push on this prediction",
            ),
            key=key,
        )
    elif kind == "fairness":
        st.dataframe(pd.DataFrame(block["groups"]), hide_index=True)
    elif kind == "curve":
        st.plotly_chart(
            curve([p["rows"] for p in block["points"]], [p["score"] for p in block["points"]], "Training rows"), key=key
        )
    elif kind == "dependence":
        st.plotly_chart(curve(block["grid"], block["mean"], block["column"]), key=key)
    elif kind == "groups":
        p = block["points"]
        st.plotly_chart(
            go.Figure(go.Scatter(x=p["x"], y=p["y"], mode="markers", marker={"color": p["group"]})), key=key
        )


def follow(job_id: str) -> None:
    """Show live progress from the job's event stream."""
    with st.status("Waiting for a worker…", expanded=True) as status:
        headers = {"Authorization": f"Bearer {st.session_state.token}"}
        with httpx.stream(
            "GET", f"{API}/v1/jobs/{job_id}/events", headers=headers, timeout=httpx.Timeout(10, read=60)
        ) as stream:
            event = ""
            for line in stream.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "stage":
                        status.update(label=data["text"] + "…")
                    elif event == "decision":
                        st.write(("⚠️ " if data["level"] in {"warning", "critical"} else "") + data["title"])
                    elif event == "race":
                        st.caption(f"{data['label']}: {data['score']:.4f} on {data['rows']:,} rows")
                    elif event == "end":
                        status.update(
                            label="Done" if data["status"] == "done" else data["error"] or data["status"],
                            state="complete" if data["status"] == "done" else "error",
                        )


def show_report(job: dict) -> None:
    r = job["report"]
    e = r["evaluation"]
    {"strong": st.success, "useful": st.success, "none": st.error}.get(r["verdict"]["level"], st.warning)(
        f"**{r['verdict']['title']}.** {r['verdict']['text']}"
    )
    results, new, decisions, explain, trust, deploy = st.tabs(
        ["Results", "Predict new data", "Decisions", "Explain", "Trust", "Export and deploy"]
    )
    with new:
        st.write(f"Load a file with the same columns as the training table. It does not need {r['target']}.")
        rows = st.file_uploader("New rows", ["csv", "tsv", "xlsx"], key="new-rows")
        if rows and (
            found := api(
                "POST", f"/v1/jobs/{job['id']}/predict", timeout=300, files={"file": (rows.name, rows.getvalue())}
            )
        ):
            answer = found.json()
            st.success(f"Predicted {answer['rows']:,} rows.")
            for note in answer["notes"]:
                st.warning(note)
            if answer["check"]:
                st.write("Compared with the real outcomes in your file:", answer["check"])
            st.dataframe(pd.DataFrame(answer["preview"]["rows"], columns=answer["preview"]["columns"]), hide_index=True)
            st.download_button("Download all predictions", answer["csv"], "predictions.csv", type="primary")
    with results:
        left, right = st.columns(2)
        left.dataframe(
            pd.DataFrame(
                [{"Measure": k, "Model": v, "Baseline": e["baseline"].get(k)} for k, v in e["metrics"].items()]
            ),
            hide_index=True,
        )
        left.caption(f"Baseline: {e['baseline']['name'].lower()}")
        right.plotly_chart(
            bars([{"label": m["label"], "value": m["score"]} for m in r["leaderboard"]], "Cross-validated score"),
            key="board",
        )
        if r["task"] == "binary":
            left.plotly_chart(curve(e["roc"]["x"], e["roc"]["y"], "False alarm rate", True), key="roc")
            points = e["calibration"]["points"]
            right.plotly_chart(
                curve(
                    [p["predicted"] for p in points],
                    [p["actual"] for p in points],
                    "Predicted chance, against what happened",
                    True,
                ),
                key="calibration",
            )
    with decisions:
        for d in r["decisions"]:
            st.markdown(f"**{d['title']}.** {d['reason']}" + (f" *{d['question']}*" if d["question"] else ""))
        st.subheader("Next steps")
        st.markdown("\n".join(f"- {s}" for s in r["next_steps"]))
    with explain:
        st.plotly_chart(
            bars(
                [{"label": i["column"], "value": i["importance"]} for i in r["importance"]],
                "Test score lost when the column is shuffled",
            ),
            key="importance",
        )
        column = st.selectbox("Effect of one column", [d["column"] for d in r["dependence"]])
        effect = next(d for d in r["dependence"] if d["column"] == column)
        st.plotly_chart(curve(effect["grid"], effect["mean"], column), key="effect")
    with trust:
        c = r["conformal"]
        st.metric(f"Coverage of calibrated answers, aiming for {c['level']:.0%}", f"{c['coverage']:.1%}")
        st.plotly_chart(
            curve([p["rows"] for p in r["learning_curve"]], [p["score"] for p in r["learning_curve"]], "Training rows"),
            key="learning",
        )
        fresh = st.file_uploader("Check newer data for drift", ["csv", "tsv"])
        if fresh and (
            found := api("POST", f"/v1/jobs/{job['id']}/drift", files={"file": (fresh.name, fresh.getvalue())})
        ):
            st.dataframe(pd.DataFrame(found.json()["columns"])[["column", "psi", "level"]], hide_index=True)
    with deploy:
        if st.button("Prepare the zip") and (reply := api("GET", f"/v1/jobs/{job['id']}/export")):
            st.download_button(
                "Download script, notebook, service and model card",
                reply.content,
                f"{r['target']}-model.zip",
                type="primary",
            )
        if st.button("Create a prediction endpoint") and (reply := api("POST", f"/v1/jobs/{job['id']}/deploy")):
            key = reply.json()["api_key"]
            row = {f["name"]: f["value"] for f in r["form"]}
            st.warning("Copy this key now. It is shown only once.")
            st.code(
                f"curl {API}/v1/predict \\\n  -H 'X-API-Key: {key}' \\\n  -H 'Content-Type: application/json' \\\n  -d '{json.dumps([row])}'",
                "bash",
            )
        st.code(r["code"], "python")


def main() -> None:
    if "token" not in st.session_state:
        sign_in()
    with st.sidebar:
        st.title("AutoML Agent")
        upload = st.file_uploader("Load a table", ["csv", "tsv", "xlsx"])
        if upload and st.session_state.get("uploaded") != upload.file_id:
            with st.spinner("Reading…"):
                reply = api("POST", "/v1/datasets", timeout=600, files={"file": (upload.name, upload)})
            if reply:
                st.session_state.uploaded, st.session_state.dataset = upload.file_id, reply.json()["id"]
                st.session_state.pop("job", None)
        tables = (api("GET", "/v1/datasets") or httpx.Response(200, json=[])).json()
        names = {d["id"]: d["name"] for d in tables}
        if names:
            ids = list(names)
            chosen = st.selectbox(
                "Your tables",
                ids,
                ids.index(st.session_state.dataset) if st.session_state.get("dataset") in ids else 0,
                format_func=names.get,
            )
            if chosen != st.session_state.get("dataset"):
                st.session_state.dataset = chosen
                st.session_state.pop("job", None)
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
        st.caption("Developed by Kopila Devkota")
    if not names:
        st.header("Load a table to begin")
        st.write("CSV, TSV or Excel, up to 1 GB. Files are encrypted when stored and deleted automatically.")
        footer()
        return

    dataset = api("GET", f"/v1/datasets/{st.session_state.dataset}").json()
    profile, columns = dataset["overview"]["profile"], [c["name"] for c in dataset["overview"]["profile"]["columns"]]
    st.header(dataset["name"])
    a, b, c = st.columns(3)
    a.metric("Rows", f"{profile['rows_total']:,}")
    b.metric("Columns", profile["n_columns"])
    c.metric("Data quality", f"{profile['quality_score']} / 100")
    with st.expander("Look at the data", expanded="job" not in st.session_state):
        st.dataframe(
            pd.DataFrame(dataset["overview"]["preview"]["rows"], columns=dataset["overview"]["preview"]["columns"]),
            hide_index=True,
        )
        for issue in profile["issues"][:6]:
            st.markdown(f"**{issue['title']}.** {issue['detail']}")
    with st.form("train"):
        x, y, z = st.columns([2, 1, 3])
        target = x.selectbox(
            "Predict",
            columns,
            columns.index(dataset["settings"]["target"]) if dataset["settings"].get("target") in columns else 0,
        )
        budget = y.selectbox("Effort", ["quick", "balanced", "thorough"])
        drop = z.multiselect(
            "Leave out",
            [n for n in columns if n != target],
            [n for n in dataset["settings"].get("drop", []) if n != target],
        )
        go_train = st.form_submit_button("Train", type="primary")
    if go_train and (
        reply := api(
            "POST", "/v1/jobs", json={"dataset_id": dataset["id"], "target": target, "budget": budget, "drop": drop}
        )
    ):
        job = reply.json()
        if not job.get("cached"):
            follow(job["id"])
        st.session_state.job = job["id"]
    if "job" not in st.session_state:
        finished = [j for j in api("GET", f"/v1/jobs?dataset_id={dataset['id']}").json() if j["status"] == "done"]
        if finished:
            st.session_state.job = finished[0]["id"]
    job = api("GET", f"/v1/jobs/{st.session_state.job}").json() if "job" in st.session_state else None
    if job and job["status"] == "done":
        show_report(job)
    elif job and job["error"]:
        st.error(job["error"])

    st.subheader("Ask the agent")
    log = st.session_state.setdefault("log", {}).setdefault(dataset["id"], [])
    if question := st.chat_input("Average fare by class"):
        body = {"text": question, **({"job_id": job["id"]} if job and job["status"] == "done" else {})}
        if reply := api("POST", f"/v1/datasets/{dataset['id']}/chat", timeout=180, json=body):
            answer = reply.json()
            log.append((question, answer))
            if answer.get("job"):
                follow(answer["job"]["id"])
                st.session_state.job = answer["job"]["id"]
                st.rerun()
    for number, (question, answer) in enumerate(log):
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            st.write(answer["text"])
            for index, block in enumerate(answer["blocks"]):
                draw(block, f"chat-{number}-{index}")
    footer()


main()
