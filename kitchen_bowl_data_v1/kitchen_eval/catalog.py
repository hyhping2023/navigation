"""Join the approved Chinese task instructions to their scoring criteria."""
import hashlib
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
            if "allow_same_sample" in rule and (
                type(rule["allow_same_sample"]) is not bool or rule["kind"] != "event" or not rule.get("after")
            ):
                raise ValueError(f"Invalid prerequisite timing: {code}/{rule['id']}")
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

def recorded_catalog(config):
    """Resolve the task definitions that were in force when the run was made."""
    if "task_catalog" in config:
        return config["task_catalog"]
    versions = config.get("versions", {})
    keys = ("kitchen_eval/criteria.json", "TASK_SCENARIOS.md")
    if not any(key in versions for key in keys):
        return load_catalog()
    recorded = tuple(versions.get(key) for key in keys)
    archives = {
        ("03b6a9b32e61d5d3106e4a6dea7117fe12c4bba03dbaa68e80fb5a2c0d94212f",
         "39a8909fe0e17566fa9beea1e328df0c9915317b0322f51f278931a00f2f7723"): "measuring_cup_catalog.json",
        ("3e635f2265c2c77395bd80728dcdbadfe00461379db2641d33a23686e1d347da",
         "33a164713b1cf8841473df18d28ce1f7e45234ed20881f6b1fd2ad9480ac06c7"): "measuring_cup_strict_timing_catalog.json",
        ("a8bb699fb988180fca4bf7e715700f201ecd8d783cfebfc70d53cbd88021a4f5",
         "4493fda7dc2512861e08f47819e880a24ff9b366838d08290fabd3dd0de9ff92"): "pre_seasoning_catalog.json",
        ("a8bb699fb988180fca4bf7e715700f201ecd8d783cfebfc70d53cbd88021a4f5",
         "6cd8b110a0a8efe99f2c2eb3ea54d5dd969803e6d570f80f9c4bf1739fe6637d"): "pre_seasoning_catalog.json",
        ("01236036284668db564224b88449c2714724f88b546a766213726a004ca9a283",
         "6efc49d4c67d967b5df5dc3af4953fc927d29db1a2d974c37b7dc1aadf69ca77"): "pre_water_catalog.json",
    }
    if recorded in archives:
        return json.loads((PACKAGE / "archives" / archives[recorded]).read_text(encoding="utf-8"))
    if recorded == tuple(hashlib.sha256((ROOT / key).read_bytes()).hexdigest() for key in keys):
        return load_catalog()
    raise ValueError("No matching task catalog for the recorded instructions and scoring criteria")
