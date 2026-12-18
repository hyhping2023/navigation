import argparse
import json
from pathlib import Path
import sys

from .catalog import load_catalog, PACKAGE, ROOT
from .dashboard import build_data
from .scoring import evaluate


def main():
    parser = argparse.ArgumentParser(description="Fixed-kitchen task catalogue and evidence scorer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    show = commands.add_parser("show")
    show.add_argument("task")
    score = commands.add_parser("score")
    source = score.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path, help="One normalized JSON episode")
    source.add_argument("--example", help="ID from examples/scoring_traces.json")
    build = commands.add_parser("build-page")
    build.add_argument("--check", action="store_true", help="Check whether the committed page data is up to date")
    report = commands.add_parser("build-report", help="Build the portable Chinese task and recovery report")
    report.add_argument("--check", action="store_true", help="Check the generated HTML against its sources")
    args = parser.parse_args()
    try:
        if args.command in {"build-page", "build-report"}:
            if args.command == "build-report":
                from .task_report import build_task_report
                path, data = ROOT / "dashboard/report.html", build_task_report()
            else:
                path, data = ROOT / "dashboard/data.js", build_data()
            if args.check:
                if not path.is_file() or path.read_text(encoding="utf-8") != data:
                    raise ValueError(f"Run python3 -m kitchen_eval {args.command} to refresh the page")
            else:
                path.write_text(data, encoding="utf-8")
            print(path)
            return
        tasks = load_catalog()
        if args.command == "list":
            for task in tasks.values():
                print(task["id"], task["role"], task["title"], sep="\t")
            return
        if args.command == "show":
            result = tasks[args.task.upper()]
        else:
            if args.trace:
                episode = json.loads(args.trace.read_text(encoding="utf-8"))
            else:
                examples = json.loads((PACKAGE / "examples/scoring_traces.json").read_text(encoding="utf-8"))
                episode = {e["id"]: e for e in examples}[args.example]
            if not isinstance(episode, dict) or not isinstance(episode.get("task"), str):
                raise ValueError("Trace must specify a task ID")
            result = evaluate(tasks[episode["task"]], episode)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        print(f"kitchen_eval: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
