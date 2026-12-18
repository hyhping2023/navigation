"""Join private, measured physics evidence to its deterministic kitchen reset."""

import argparse
import json
import math

from .scorer import TASKS, number, require, score, vector


BODY_ALIASES = {
    "WaterBottle_A": "bottle",
    "Cup_A1": "cup",
    "Cup_A2": "cup2",
    "Plate_A1": "plate",
    "Tomato_B": "tomato",
    "Carrot_B": "carrot",
    "Cucumber_B": "cucumber",
    "Knife_B": "knife",
    "FridgeBottle_A": "drink_a",
    "FridgeBottle_B": "drink_b",
    "FridgeBox_A": "box",
}
MARKERS = {
    "blue_target": "blue",
    "green_target": "green",
    "green_zone": "green",
    "yellow_zone": "yellow",
    "tool_outline": "tool",
    "prepared_zone": "ready",
    "clear_zone": "work",
    "parking_zone": "parking",
    "service_zone": "service",
    "pickup_zone": "pickup",
    "shelf_slot": "slot",
    "dining_zone": "dining",
}
CAPABILITIES = (
    "contact_shapes",
    "support_contacts",
    "rigid_geometry",
    "rigid_twist",
    "hand_relative_speed",
    "safety_monitor",
)
B_STATION = {"U4", "U5", "T2", "T3", "C", "L3", "S1", "S2"}


def direction(marker):
    a = math.radians(number(marker["yaw_deg"]))
    return [math.cos(a), math.sin(a)]


def line(marker):
    mid = vector(marker["center_m"], 3)
    d = direction(marker)
    length = number(marker["size_m"][0])
    require(length > 0, "invalid line length")
    return [[mid[i] + sign * length * d[i] / 2 for i in (0, 1)] for sign in (-1, 1)]


def configure(manifest, calibration):
    """Return scorer config and entity mapping, retaining all movable distractors."""
    task = manifest["task_id"]
    require(task in TASKS, "unknown task")
    roles = manifest["roles"]
    inv = manifest["objects"]
    require(isinstance(inv, dict) and all(isinstance(k, str) for k in inv), "invalid reset inventory")
    aliases = {k: BODY_ALIASES.get(k, k) for k in inv}
    station_table = "TableB" if task in B_STATION else "TableA"
    aliases.update(
        {
            station_table: "table",
            "CuttingBoard": "board",
            "FridgeShelf": "shelf",
            "BasinBottom": "basin",
            "FridgeDoor": "door",
        }
    )
    cfg = {"inventory": [aliases[k] for k in inv], "regions": {}}
    markers = manifest["regions"]
    for name, internal in MARKERS.items():
        if name not in markers:
            continue
        m = markers[name]
        mid = vector(m["center_m"], 3)
        size = vector(m["size_m"], 2)
        cfg["regions"][internal] = dict(
            center=mid[:2], half=[v / 2 for v in size], yaw=math.radians(number(m["yaw_deg"])), z=[-1e5, 1e5]
        )
        if internal == "tool":
            cfg["tool_support"] = aliases[m["support"]]
    for ring in ("serving_ring", "storage_ring"):
        if ring in markers:
            cfg["ring"] = vector(markers[ring]["center_m"], 3)[:2]
    if "alignment_line" in markers:
        cfg["line"] = line(markers["alignment_line"])
    if "cut_line" in markers:
        cfg["cut_line"] = line(markers["cut_line"])
        cfg["line"] = cfg["cut_line"]
    if "handle_end" in markers:
        cfg["tool_axis"] = direction(markers["handle_end"])
    if task == "P1":
        cfg["hand"] = roles["hand"]
    if task == "P2":
        cfg["hand"] = roles["receiver"]
        require({cfg["hand"], roles["giver"]} == {"left", "right"}, "invalid handoff roles")
    if task == "T1":
        back = direction(markers["diner_direction"])
        cfg.update(diner_right=[back[1], -back[0]], diner_back=back)
    if task in ("C", "L3"):
        cfg.update(prep_hand=roles["prep_hand"], tool_hand=roles["tool_hand"])
        require(aliases[roles["target"]] == "cucumber", "unsupported preparation target")
    if task in ("U3", "T5", "F", "L1", "L2"):
        if task != "U3" or roles["direction"] != "close":
            cfg["door_clear_angle"] = number(calibration["door_clear_angle_rad"])
        if task == "U3":
            cfg["mode"] = roles["direction"]
        if task in ("F", "T5", "L1") or (task == "U3" and cfg["mode"] == "open"):
            require(calibration["handle_shape_verified"] is True, "missing verified fridge handle shape")
        if task != "U3" or cfg["mode"] == "close":
            cfg["regions"]["shelf"] = calibration["fridge_cavity"]
            cfg["front_y"] = number(calibration["front_y"])
        if task in ("F", "L1"):
            cfg.update(
                front_right=[-1, 0], side=roles["target_side"], expected_target=aliases[roles["target"]]
            )
        if task in ("L2", "T5"):
            require(
                {aliases[roles["old"]], aliases[roles["new"]]} == {"drink_a", "drink_b"},
                "invalid stock roles",
            )
            cfg["expected_old"] = aliases[roles["old"]]
    if task in ("S1", "S2"):
        require(calibration["basin_bottom_verified"] is True, "missing verified basin bottom shape")
        cfg["regions"]["sink"] = calibration["sink_basin"]
    return cfg, aliases


def score_manifest(manifest, trace, calibration=None):
    task = None
    try:
        task = manifest["task_id"]
        require(
            trace["schema"] == "kitchen-evaluator-v1" and trace["physics_hz"] == 60,
            "wrong trace version or rate",
        )
        for key in ("instance_id", "physical_id"):
            require(
                isinstance(trace[key], str) and trace[key] and trace[key] == manifest[key], f"wrong {key}"
            )
        require(
            all(trace["capabilities"][n] is True for n in CAPABILITIES),
            "missing measured telemetry capability",
        )
        if task in ("P1", "P2", "U5", "C", "L3", "F", "T5", "L1", "L2") or (
            task == "U3" and manifest["roles"]["direction"] == "open"
        ):
            require(
                trace["capabilities"]["pad_patches"] is True,
                "missing calibrated finger pad contact classification",
            )
        if task in ("C", "L3"):
            require(trace["capabilities"]["blade_reference"] is True, "missing controlled blade reference")
        if task in ("U3", "F", "T5", "L1", "L2"):
            require(trace["capabilities"]["passive_door"] is True, "missing passive hinge telemetry")
        cfg, aliases = configure(manifest, calibration or {})

        def rename(name):
            prefix, sep, suffix = name.partition(".")
            return aliases.get(prefix, prefix) + sep + suffix

        frames = []
        for f in trace["frames"]:
            require(set(f["objects"]) == set(manifest["objects"]), "trace inventory differs from reset")
            objects = {}
            for raw, b in f["objects"].items():
                objects[aliases[raw]] = dict(
                    b,
                    supports=[rename(n) for n in b["supports"]],
                    base_supports=[rename(n) for n in b["base_supports"]],
                )
            pairs = []
            for p in f["contacts"]:
                a, b = rename(p["a"]), rename(p["b"])
                if task in ("C", "L3", "U5"):
                    require(a != "knife" and b != "knife", "unresolved tool contact shape")
                pairs.append(dict(p, a=a, b=b))
            frames.append(dict(f, objects=objects, contacts=pairs))
        return score(task, cfg, frames)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as err:
        return dict(
            task=task,
            valid=False,
            success=False,
            stages={},
            first_failure="invalid_evidence",
            detail=str(err),
            failure_tick=None,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", help="One private reset instance JSON")
    p.add_argument("trace", help="One private evaluator trace JSON")
    p.add_argument("--calibration", help="Measured fixture geometry JSON")
    args = p.parse_args()

    def load(path):
        import gzip
        opener=gzip.open if str(path).endswith(".gz") else open
        with opener(path,"rt",encoding="utf-8") as stream:
            return json.load(stream)

    result = score_manifest(
        load(args.manifest), load(args.trace), load(args.calibration) if args.calibration else None
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
