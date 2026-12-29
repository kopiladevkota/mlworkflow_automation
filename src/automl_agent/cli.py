"""automl-agent: train from the terminal, or chat with a table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import Session, __version__
from .search import BUDGETS
from .util import AgentError, fmt


def _progress(event: str, **data) -> None:
    if event == "stage":
        print(f"\n{data['text']}", file=sys.stderr)
    elif event == "decision":
        print(f"  {'!' if data['level'] in {'warning', 'critical'} else '-'} {data['title']}", file=sys.stderr)
    elif event == "race":
        print(f"    {data['label']:<22} {data['score']:.4f}  ({data['rows']:,} rows)", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automl-agent", description="Glass-box AutoML. Developed by Kopila Devkota.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("file", help="CSV, TSV or Excel file")
    parser.add_argument("-t", "--target", help="column to predict (guessed when left out)")
    parser.add_argument("-b", "--budget", choices=list(BUDGETS), default="quick")
    parser.add_argument(
        "-d", "--drop", action="append", default=[], metavar="COLUMN", help="leave a column out (repeatable)"
    )
    parser.add_argument("-o", "--out", type=Path, help="folder for the script, notebook, service and model card")
    parser.add_argument(
        "-p", "--predict", type=Path, metavar="FILE", help="after training, predict the rows of this file"
    )
    parser.add_argument("--chat", action="store_true", help="ask questions instead of training straight away")
    args = parser.parse_args(argv)
    session = Session()
    try:
        session.load(Path(args.file), Path(args.file).name)
        session.source = Path(args.file).read_bytes() if Path(args.file).stat().st_size < 200_000_000 else None
        if args.target:
            session.set_target(args.target)
        session.settings.drop = args.drop
        if args.chat:
            print(session.ask("overview")["text"])
            while (line := input("\n> ").strip()) not in {"quit", "exit"}:
                print(session.ask(line, _progress)["text"])
            return 0
        result = session.train(args.budget, _progress)
    except AgentError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except EOFError:
        return 0
    print(f"\n{result['verdict']['title']}\n{result['verdict']['text']}")
    for step in result["next_steps"]:
        print(f"  * {step}")
    if args.predict:
        try:
            answer = session.predict_file(args.predict, args.predict.name)
        except (AgentError, OSError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        path = args.predict.with_name(args.predict.stem + "_predictions.csv")
        path.write_text(answer["csv"], encoding="utf-8")
        print(f"\nPredicted {answer['rows']:,} rows. Saved to {path}")
        for note in answer["notes"]:
            print(f"  ! {note}")
        if answer["check"]:
            print(
                "  Compared with the real outcomes in the file: "
                + ", ".join(f"{k.replace('_', ' ')} {fmt(v)}" for k, v in answer["check"].items())
            )
    if args.out:
        for name, content in session.export().items():
            path = args.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
