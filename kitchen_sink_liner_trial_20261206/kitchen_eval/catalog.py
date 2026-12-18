"""Join the approved Chinese task instructions to their scoring criteria."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent


def load_catalog():
    rubrics = json.loads((PACKAGE / "criteria.json").read_text(encoding="utf-8"))
    tasks = {}
    group = None
    for line in (ROOT / "TASK_SCENARIOS.md").read_text(encoding="utf-8").splitlines():
        heading = re.fullmatch(r"### ([A-E])．(.+)", line)
        if heading:
            group = heading.groups()
        if not re.match(r"^\| [A-E]\d+ \|", line):
            continue
        code, role, instruction, acceptance = [s.strip() for s in line.strip("|").split("|")]
        if not group or code[0] != group[0] or code in tasks or role not in {"诊断", "工单"}:
            raise ValueError(f"Invalid task row: {code}")
        rubric = rubrics[code]
        rules = rubric["criteria"]
        seen = set()
        for rule in rules:
            key = rule["id"]
            if key in seen or rule["kind"] not in {"event", "terminal"} or not rule["label"]:
                raise ValueError(f"Invalid criterion: {code}/{key}")
            seen.add(key)
        event_ids = {r["id"] for r in rules if r["kind"] == "event"}
        # Dependencies refer to earlier event declarations, preventing cycles.
        earlier = set()
        for rule in rules:
            if not set(rule.get("after", [])) <= (earlier & event_ids):
                raise ValueError(f"Invalid prerequisite: {code}/{rule['id']}")
            earlier.add(rule["id"])
        if not rules:
            raise ValueError(f"No criteria: {code}")
        tasks[code] = dict(id=code, group=group[0], category=group[1], role=role,
                           instruction=instruction, acceptance=acceptance, **rubric)
    if set(tasks) != set(rubrics):
        raise ValueError("Task IDs differ between the specification and criteria.json")
    return tasks
