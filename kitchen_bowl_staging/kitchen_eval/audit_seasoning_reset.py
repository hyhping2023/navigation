"""Replay the measured common-reset seasoning channel through D1/D3/D4 observers."""
import argparse
import hashlib
import json
from pathlib import Path

from .catalog import load_catalog
from .seasoning import CUBES, SALT_FILL_G
from .suite_evidence import SuiteObserver


def audit(receipt_path):
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    if not (receipt.get("completed") and receipt.get("passed") and receipt.get("fixture_only")
            and receipt.get("stage") == "scene/kitchen.usda"):
        raise ValueError("Expected a completed, passing seasoning fixture from the composed kitchen")
    reset = receipt["phases"]["reset"]
    station = reset["sensor"]
    expected = {
        "salt_lifted": False, "salt_held": False, "salt_in_tray": True, "flowing": False,
        "remaining_g": SALT_FILL_G, "pot_step_g": 0., "pot_g": 0., "spilled_g": 0.,
        "lid_seated": True, "lid_reclosed": False, "jar_open": False,
        "jar_ids": list(CUBES), "picked_ids": [], "pot_ids": [], "food_ids": [],
        "deposited_ids": [], "held_ids": [],
    }
    incorrect = [key for key, value in expected.items() if station.get(key) != value]
    if incorrect:
        raise ValueError("Absent or unexpected reset sensor readings: " + ", ".join(incorrect))
    if reset["hands"] != {"left": [], "right": []} or any(parent == "Pot" for _, parent in reset["support"]):
        raise ValueError("Fixture reset had a grasp or a recorded payload in the pot")
    # The parked, settled setup precedes the first cutting or cooking action.
    # Omit unrecorded kinematics and thermal measurements. The empty bodies and
    # touched structures satisfy the observer API but supply no motion evidence.
    facts = dict(seasoning=station, hands=reset["hands"], support=reset["support"],
                 contents={"Pot": []}, cuts=[], bodies={}, touched=[])
    tasks = load_catalog()
    outcome = {}
    unknown = {}
    for task in ("D1", "D3", "D4"):
        prefix = ("sugar_", "jar_") if task == "D3" else ("salt_",)
        keys = [r["id"] for r in tasks[task]["criteria"] if r["id"].startswith(prefix)]
        values = SuiteObserver(task).sample(0., facts)
        outcome[task] = {key: values[key] for key in keys}
        absent = SuiteObserver(task).sample(0., {**facts, "seasoning": None})
        unknown[task] = {key: absent[key] for key in keys}
    passed = (sum(len(v) for v in outcome.values()) == 10
              and all(value is False for row in outcome.values() for value in row.values())
              and all(value is None for row in unknown.values() for value in row.values()))
    return dict(passed=passed, source=receipt_path.name, source_sha256=hashlib.sha256(raw).hexdigest(),
                phase="reset", fixture_time_s=reset["t"], scored_time_s=0.,
                scope="CPU replay of the measured reset seasoning dictionary and contact support into "
                "SuiteObserver.sample. The fixture starts with intact foods and no pot support loads. "
                "It evaluates seasoning criteria. The recorded reset has no body velocities or thermal channels.",
                required_measurements={key: station[key] for key in expected},
                observed_criteria=outcome, removed_channel_control=unknown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.receipt)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")
    if not result["passed"]:
        raise SystemExit(1)
