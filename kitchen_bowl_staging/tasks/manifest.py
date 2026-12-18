"""Build deterministic, private candidate reset manifests in kitchen-layout coordinates."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

if __package__:
    from .cards import CARDS
    from .reach import TCP_RADIUS, blocked, center_distance, fridge_candidates
else:
    from cards import CARDS
    from reach import TCP_RADIUS, blocked, center_distance, fridge_candidates

SOURCE = Path(__file__).resolve().parents[2] / "kitchen_design_v1"
VERSION = "kitchen-reset-candidate-0.2.2"
RNG_VERSION = "kitchen-reset-candidate-0.2.1"
SIZES = {"train": 8, "dev": 8, "id": 12, "shift": 12}
SURFACES = {
    "TableA": (0.52, 2.32, 0.4005, 1.0995, 0.85),
    "TableB": (0.5205, 1.2195, 1.10, 2.90, 0.85),
    "CuttingBoard": (0.749, 0.991, 2.10, 2.436, 0.872),
    # Conservative subset of the interior shelf, checked against layout and props.
    "FridgeShelf": (1.415, 1.825, 0.567, 0.837, 1.128),
}
DOCK = {
    "table_a": (2.70, 0.75, 180.0),
    "fridge": (2.19, 1.49, -90.0),
    "board": (1.60, 2.15, 180.0),
    "sink": (1.60, 3.08, 180.0),
}
COLOR = {
    "blue": [0.02, 0.28, 0.95],
    "green": [0.08, 0.74, 0.18],
    "yellow": [0.95, 0.75, 0.03],
    "white": [0.97, 0.97, 0.97],
    "orange": [0.96, 0.34, 0.04],
}
K = "Knife_B"
CU, CA, TO = "Cucumber_B", "Carrot_B", "Tomato_B"
WA, PL, BOX, CUP = "WaterBottle_A", "Plate_A1", "StorageBox_A", "Cup_A1"
FA, FB, FO = "FridgeBottle_A", "FridgeBottle_B", "FridgeBox_A"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


@lru_cache(maxsize=1)
def source():
    layout = json.loads((SOURCE / "layout.json").read_text(encoding="utf-8"))
    return layout, {o["id"]: o for o in layout["objects"]}


@lru_cache(maxsize=1)
def asset_hashes():
    return {
        name: digest((SOURCE / name).read_bytes())
        for name in ("layout.json", "scene/props.usda", "scene/workstations.usda", "scene/kitchen.usda")
    }


def quaternion(rx=0.0, ry=0.0, rz=0.0):
    """Extrinsic XYZ in degrees. Rotate prim-local geometry, then translate its origin."""
    x, y, z = (math.radians(v) * 0.5 for v in (rx, ry, rz))
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    return [
        round(v, 10)
        for v in (
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        )
    ]


def rotation_matrix(q):
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def bounds(name, pose):
    """Conservative 3D AABB around actual collision geometry, including asymmetric knife."""
    rotation = rotation_matrix(pose["orientation_xyzw"])
    center = pose["position_m"][:]
    size = source()[1][name]["size_m"]
    if name == K:
        # Blade y=[0,.18], handle y=[-.11,0]; both have bottom local z=0.
        size = [0.03, 0.29, 0.020]
        center = [p + row[1] * 0.035 + row[2] * 0.010 for p, row in zip(center, rotation)]
    if name == TO:
        half = [0.035] * 3
    elif name in (K, BOX, FO):
        half = [sum(abs(a) * s * 0.5 for a, s in zip(row, size)) for row in rotation]
    else:
        # Cylinders and the enclosing cylinder for the cone have local axis +Z.
        r, h = (0.02, 0.15) if name == CU else (0.02, 0.12) if name == CA else (size[0] * 0.5, size[2])
        half = [r * math.hypot(row[0], row[1]) + 0.5 * h * abs(row[2]) for row in rotation]
    return tuple((p - h, p + h) for p, h in zip(center, half))


def overlap(a, b, tol=1e-6):
    return all(min(x[1], y[1]) - max(x[0], y[0]) > tol for x, y in zip(a, b))


def static_errors(record):
    dock = record["dock"]
    errors = ["CAD base intersects " + f for f in blocked(*dock["position_m"][:2], dock["yaw_deg"])]
    objects = record["objects"]
    boxes = {name: bounds(name, p) for name, p in objects.items()}
    # Original workstations include a fixed tabletop fridge and a raised board.
    blockers = [
        ("MiniFridge", ((1.38, 1.86), (0.49855, 1.025), (0.851, 1.351))),
        ("CuttingBoard", ((0.74, 1.0), (1.84865, 2.45135), (0.852, 0.876))),
    ]
    for name, p in objects.items():
        box = boxes[name]
        support = p["support"]
        if support == PL:
            cx, cy, cz = objects[PL]["position_m"]
            px, py, _ = p["position_m"]
            ext = source()[1][name]["size_m"][0] * 0.5
            if math.hypot(px - cx, py - cy) + ext > 0.13 + 1e-6:
                errors.append(f"{name} over plate rim")
            top = cz + 0.01
        else:
            sx, ex, sy, ey, top = SURFACES[support]
            if not (
                sx - 1e-6 <= box[0][0] <= box[0][1] <= ex + 1e-6
                and sy - 1e-6 <= box[1][0] <= box[1][1] <= ey + 1e-6
            ):
                errors.append(f"{name} footprint outside {support}")
        if abs(box[2][0] - top) > 0.0001:
            errors.append(f"{name} bottom off {support}")
        for fixture, obstacle in blockers:
            if fixture == support:
                continue
            if fixture == "MiniFridge" and support == "FridgeShelf":
                continue
            if overlap(box, obstacle):
                errors.append(f"{name} intersects {fixture}")
    for i, (name, box) in enumerate(boxes.items()):
        for other, second in list(boxes.items())[i + 1 :]:
            if overlap(box, second):
                errors.append(f"{name} overlaps {other}")
    for key, mark in record["regions"].items():
        x, y, _ = mark["center_m"]
        w, d = mark["size_m"]
        a = math.radians(mark["yaw_deg"])
        hx, hy = (abs(math.cos(a)) * w + abs(math.sin(a)) * d) / 2, (
            abs(math.sin(a)) * w + abs(math.cos(a)) * d
        ) / 2
        sx, ex, sy, ey, _ = SURFACES[mark["support"]]
        if x - hx < sx - 1e-6 or x + hx > ex + 1e-6 or y - hy < sy - 1e-6 or y + hy > ey + 1e-6:
            errors.append(f'{key} mark outside {mark["support"]}')
        if mark.get("must_start_empty"):
            for name, pose in objects.items():
                if pose["support"] == mark["support"] and overlap(
                    boxes[name][:2], ((x - hx, x + hx), (y - hy, y + hy))
                ):
                    errors.append(f"{name} intrudes on {key}")
    return errors


class Builder:
    def __init__(self, rng, shifted):
        self.rng, self.shifted = rng, shifted
        self.objects = {}
        self.regions = {}
        self.roles = {}
        self.door = 0.0
        for name, spec in source()[1].items():
            where = (
                "FridgeShelf"
                if name.startswith("Fridge")
                else (
                    "TableB"
                    if name == "PrepBowl_B"
                    else "CuttingBoard" if name.endswith("_B") else "TableA"
                )
            )
            # The source board bounding box includes its narrow handle. Use its flat body.
            xy = {K: (0.770, 2.239), TO: (0.830, 2.373), CU: (0.937, 2.334), CA: (0.856, 2.133)}
            x, y = xy.get(name, spec["center_m"][:2])
            self.place(name, x, y, where)

    def noise(self, limit):
        return self.rng.uniform(-limit, limit)

    def place(self, name, x, y, support="TableA", yaw=0.0, jitter=0.0, lying=False):
        x += self.noise(jitter) if jitter else 0.0
        y += self.noise(jitter) if jitter else 0.0
        pose = {
            "position_m": [round(x, 6), round(y, 6), 0.0],
            "orientation_xyzw": quaternion(
                90 if name == CU or lying else 0, 90 if name == CA else 0, yaw
            ),
            "support": support,
        }
        bottom = bounds(name, pose)[2][0]
        z = self.objects[PL]["position_m"][2] + 0.01 if support == PL else SURFACES[support][-1]
        pose["position_m"][2] = round(z - bottom, 6)
        self.objects[name] = pose

    def mark(
        self, key, x, y, w, d, support="TableA", color="blue", shape="rectangle", yaw=0.0, empty=False
    ):
        self.regions[key] = dict(
            center_m=[round(x, 6), round(y, 6), SURFACES[support][-1] + 0.0005],
            size_m=[w, d],
            yaw_deg=yaw,
            shape=shape,
            color=COLOR[color][:],
            support=support,
            must_start_empty=empty,
        )

    def table_a(self, task, hand):
        if task in ("P1", "P2"):
            self.place(WA, 2.07, 0.86, jitter=0.012)
            if self.shifted:
                self.place(BOX, 2.102, 0.714, jitter=0.005)
            self.mark("blue_target", 2.09, 0.52, 0.16, 0.16, empty=True)
            self.roles = {"hand": hand} if task == "P1" else {"receiver": hand, "giver": other(hand)}
            return
        self.place(BOX, 0.96, 0.94)
        if task == "U1":
            self.place(WA, 2.09, 0.78, yaw=self.noise(18), jitter=0.012, lying=True)
        elif task in ("U2", "T4"):
            self.place(PL, 2.115, 0.59, jitter=0.012)
            self.mark("serving_ring", 2.115, 0.925, 0.27, 0.27, shape="circle", empty=True)
            if task == "T4":
                x, y, _ = self.objects[PL]["position_m"]
                self.place(CUP, x, y, PL, jitter=0.005)
        else:
            self.place(PL, 2.14 if self.shifted else 2.105, 0.60, jitter=0.012)
            self.place(CUP, 1.963, 0.887, jitter=0.012)
            self.place(WA, 2.21, 0.925, jitter=0.012)
            self.mark(
                "diner_direction", 2.274, 0.60, 0.065, 0.025, color="white", shape="arrow", yaw=180
            )

    def fridge(self, task, hand):
        for name, x in [(FA, 1.50), (FB, 1.72)]:
            self.place(name, x, 0.65, "FridgeShelf", jitter=0.008)
        if self.shifted:
            self.place(
                FO, 1.61 + (0.052 if hand == "left" else -0.052), 0.774, "FridgeShelf", jitter=0.005
            )
        side = hand if task == "F" else "right"
        target = FB if side == "left" else FA
        self.door = round(self.rng.uniform(0.0, 4.0), 5)
        if task == "U3":
            self.roles = {"direction": "open" if hand == "left" else "close"}
            if self.roles["direction"] == "close":
                self.door = round(self.rng.uniform(52, 60), 5)
        elif task in ("F", "L1"):
            self.roles = {"target": target, "target_side": side}
            if task == "F":
                self.mark("green_target", 2.03, 0.922, 0.14, 0.14, color="green", empty=True)
            else:
                self.mark("service_zone", 2.065, 0.924, 0.245, 0.165, empty=True)
                self.place(CUP, 2.245, 0.775, jitter=0.008)
        else:
            old, new = (FA, FB) if hand == "left" else (FB, FA)
            self.roles = {"old": old, "new": new}
            x, y, _ = self.objects[old]["position_m"]
            if task == "T5":
                self.door = round(self.rng.uniform(52, 60), 5)
                self.place(new, 2.03, 0.92, jitter=0.012)
                self.mark(
                    "restock_slot",
                    x + (0.079 if old == FA else -0.079),
                    y,
                    0.065,
                    0.065,
                    "FridgeShelf",
                    "green",
                    empty=True,
                )
            else:
                wait_x, take_x = (2.19, 1.98) if self.shifted else (1.98, 2.19)
                self.mark("pickup_zone", take_x, 0.925, 0.12, 0.13, "TableA", "green", empty=True)
                self.mark("restock_zone", wait_x, 0.925, 0.12, 0.13, "TableA", "yellow")
                self.place(new, wait_x, 0.925, jitter=0.010)
                self.mark("shelf_slot", x, y, 0.075, 0.075, "FridgeShelf", "green")

    def tool_marks(self):
        self.mark("tool_outline", 1.095, 2.32, 0.14, 0.34, "TableB", "white", empty=True)
        self.mark("handle_end", 1.095, 2.186, 0.038, 0.018, "TableB", "orange", "arrow", -90)

    def board(self, task, hand):
        if task in ("U5", "C", "L3"):
            self.tool_marks()
        if task in ("U4", "C", "L3"):
            line = "alignment_line" if task == "U4" else "cut_line"
            self.mark(line, 0.90, 2.235, 0.17, 0.007, "CuttingBoard", "blue", "line")
        if task in ("U4", "C", "L3"):
            self.place(
                CU,
                0.933,
                2.334,
                "CuttingBoard",
                yaw=self.noise(9) if not self.shifted else self.rng.choice([-27, 27]),
                jitter=0.004,
            )
        if task in ("C", "L3"):
            self.roles = {"prep_hand": hand, "tool_hand": other(hand), "target": CU}
            if self.shifted:
                self.place(TO, 0.829, 2.383, "CuttingBoard", jitter=0.003)
                self.place(CA, 0.866, 2.134, "CuttingBoard", jitter=0.003)
        if task == "L3":
            self.place(CA, 1.094, 1.806, "TableB", yaw=32 if self.shifted else -26, jitter=0.009)
            self.mark("prepared_zone", 1.096, 2.02, 0.18, 0.22, "TableB", "green", empty=True)
        if task == "U5":
            self.place(K, 0.771, 2.24, "CuttingBoard", yaw=self.noise(1), jitter=0.002)
        if task in ("T2", "T3"):
            self.place(K, 0.885, 1.55, "TableB")
            if task == "T2":
                self.place(CU, 0.913, 2.352, "CuttingBoard", jitter=0.008)
                self.place(CA, 0.843, 2.154, "CuttingBoard", jitter=0.005)
                self.place(TO, 0.937, 2.225, "CuttingBoard", jitter=0.006)
                self.mark("clear_zone", 0.87, 2.186, 0.238, 0.160, "CuttingBoard", "orange")
                self.mark("parking_zone", 1.102, 2.12, 0.185, 0.32, "TableB", "green", empty=True)
            else:
                xs = (0.780, 0.884, 0.929) if self.shifted else (0.934, 0.838, 0.826)
                ys = (2.263, 2.369, 2.164) if self.shifted else (2.341, 2.153, 2.365)
                for name, x, y in zip([CU, CA, TO], xs, ys):
                    self.place(name, x, y, "CuttingBoard", jitter=0.006)
                self.mark("green_zone", 1.103, 2.094, 0.19, 0.285, "TableB", "green", empty=True)
                self.mark("yellow_zone", 1.105, 2.395, 0.17, 0.17, "TableB", "yellow", empty=True)

    def sink(self, task):
        self.place("PrepBowl_B", 0.80, 1.56, "TableB")
        if task == "S1":
            self.place(CUP, 1.072, 2.77, "TableB", jitter=0.014)
        else:
            self.place(PL, 0.70, 2.60, "TableB", jitter=0.007)
            self.place(CUP, 0.665, 2.805, "TableB", jitter=0.008)
            self.place("Cup_A2", 0.78, 2.805, "TableB", jitter=0.008)
            self.mark("dining_zone", 0.70, 2.68, 0.312, 0.438, "TableB", "yellow")
            self.mark("storage_ring", 1.057, 2.685, 0.27, 0.27, "TableB", "blue", "circle", empty=True)


def other(hand):
    return "right" if hand == "left" else "left"


def instruction(task, roles):
    words = {k + "_zh": {"left": "左", "right": "右"}.get(v, v) for k, v in roles.items()}
    words["door_instruction"] = (
        "拉开冰箱门到取物角度并稳稳扶住一秒。"
        if roles.get("direction") == "open"
        else "确认门口已空后，把冰箱门关好并放手。"
    )
    return CARDS[task]["instruction"].format(**words)


def dock_pose(station, rng, shifted, index):
    x, y, heading = fridge_candidates()["selected_pose"] if station == "fridge" else DOCK[station]
    sign = -1 if index % 2 else 1
    lateral = round(sign * rng.uniform(0.03, 0.05) if shifted else rng.uniform(-0.02, 0.02), 6)
    turn = round(rng.choice([-1, 1]) * rng.uniform(8, 12) if shifted else rng.uniform(-5, 5), 6)
    # Lateral position along table edge. CAD frame +X forward and +Z up.
    if station == "fridge":
        x += lateral
    else:
        y += lateral
    return dict(
        position_m=[round(x, 6), round(y, 6), 0.0],
        yaw_deg=round(heading + turn, 6),
        lateral_offset_m=lateral,
        yaw_offset_deg=turn,
        locked=True,
    )


def instance(task, split, index):
    if task not in CARDS or split not in SIZES:
        raise ValueError("Unknown task or split")
    if split == "train" and task == "L2":
        raise ValueError("L2 is a held-out work order")
    if type(index) is not int or not 0 <= index < SIZES[split]:
        raise ValueError("Instance index out of range")
    family = "P" if task in ("P1", "P2") else task
    seed_key = f"{RNG_VERSION}/{family}/{split}/{index}"
    seed = int(digest(seed_key.encode())[:13], 16)
    rng = random.Random(seed)
    b = Builder(rng, split == "shift")
    hand = "left" if index % 2 == 0 else "right"
    station = CARDS[task]["station"]
    dock = dock_pose(station, rng, b.shifted, index)
    if station == "table_a":
        b.table_a(task, hand)
    elif station == "fridge":
        b.fridge(task, hand)
    elif station == "board":
        b.board(task, hand)
    else:
        b.sink(task)
    physical = dict(dock=dock, objects=b.objects, regions=b.regions, door_angle_deg=b.door)
    record = dict(
        schema_version=VERSION,
        task_id=task,
        split=split,
        index=index,
        instance_id=f"{task}-{split}-{index:02}",
        physical_id=digest(canonical(physical)),
        seed=seed,
        initial_family=family + "-" + split,
        frame=source()[0]["coordinate_frame"],
        asset_sha256=asset_hashes(),
        timeout_s=CARDS[task]["timeout_s"],
        instruction=instruction(task, b.roles),
        roles=b.roles,
        **physical,
    )
    record["reset"] = dict(
        arm_posture="benchmark_home",
        grippers="open",
        joint_velocity="zero",
        rigid_velocity="zero",
        settle_s=1.0,
        record_measured_state_after_settle=True,
        prop_root="/World/KitchenFrame/Props",
        pose_space="absolute_rigid_prim_in_kitchen_layout",
        orientation_convention="xyzw; replaces authored base rotation",
        visual_overlays=["bottle_positive_z_collar"] if task == "U1" else [],
    )
    record["fixtures"] = {
        "FridgeShelf": {
            "candidate_bounds_xy_m": list(SURFACES["FridgeShelf"][:4]),
            "candidate_top_z_m": 1.128,
        },
        "MiniFridge": {"hinge_xy_m": [1.37, 1.025], "clearance_angle_calibrated": False},
        "Sink": {"basin_collision_calibrated": False},
    }
    record["gates"] = {
        "release_status": "pending",
        "conditional": CARDS[task]["conditional"],
        "settled_state_measured": False,
        "collision_free_trajectory_verified": False,
        "additional": CARDS[task]["additional_release_gates"][:],
    }
    gates = record["gates"]
    gates["dock_footprint_clear"] = not blocked(*dock["position_m"][:2], dock["yaw_deg"])
    if station == "fridge":
        gates["fridge_dock_search"] = fridge_candidates().copy()
        target = b.roles.get("target", b.roles.get("old"))
        if target:
            dist = center_distance(
                *dock["position_m"][:2], dock["yaw_deg"], b.objects[target]["position_m"]
            )
            gates.update(
                bottle_center_shoulder_distance_m=round(dist, 5),
                tcp_outer_radius_m=TCP_RADIUS,
                range_limited=dist > TCP_RADIUS,
            )
            if gates["range_limited"]:
                gates["release_status"] = "range_limited"
    errors = static_errors(record)
    if errors:
        raise ValueError(f"{record['instance_id']}: {', '.join(errors)}")
    return record


def private_file(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def generate(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    summary = {
        "schema_version": VERSION,
        "status": "candidate",
        "splits": {},
        "asset_sha256": asset_hashes(),
    }
    seen = {}
    for split, n in SIZES.items():
        rows = []
        counts = {"core": 0, "conditional": 0}
        for task, card in CARDS.items():
            if split == "train" and task == "L2":
                continue
            for i in range(n):
                r = instance(task, split, i)
                group = ("P" if task in ("P1", "P2") else task, split, i)
                previous = seen.setdefault(r["physical_id"], group)
                if previous != group:
                    raise ValueError(f"Duplicate physical initialization: {group}, {previous}")
                rows.append(canonical(r) + b"\n")
                counts["conditional" if card["conditional"] else "core"] += 1
        payload = b"".join(rows)
        private_file(out / (split + ".jsonl"), payload)
        summary["splits"][split] = dict(count=len(rows), sha256=digest(payload), **counts)
    private_file(out / "index.json", canonical(summary) + b"\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cards")
    p = commands.add_parser("instance")
    p.add_argument("--task", required=True, choices=list(CARDS))
    p.add_argument("--split", required=True, choices=list(SIZES))
    p.add_argument("--index", type=int, required=True)
    p = commands.add_parser("generate")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (
            CARDS
            if args.command == "cards"
            else (
                instance(args.task, args.split, args.index)
                if args.command == "instance"
                else generate(args.output)
            )
        )
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
