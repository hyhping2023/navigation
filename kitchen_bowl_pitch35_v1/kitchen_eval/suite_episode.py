"""Public model observations and private, replayable evidence for one physical episode."""

import base64
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .catalog import load_catalog
from .scoring import evaluate

PROTOCOL = "kitchen-control-v1"
MAX_LINEAR = 0.35
MAX_YAW = 0.8


def save(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def vector(value, length, name):
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise ValueError(f"Expected {length} entries in {name}")
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in value):
        raise ValueError(f"Non-finite or invalid {name}")
    return list(map(float, value))


def validate_action(value, measured, limits):
    fields = {"joints", "base_velocity", "done"}
    if not isinstance(value, dict) or not value or not value.keys() <= fields:
        raise ValueError("Action must contain joints, base_velocity or done")
    done = value.get("done", False)
    if type(done) is not bool:
        raise ValueError("done must be boolean")
    joints = vector(value.get("joints", measured), len(measured), "joints")
    # A resting joint may be slightly beyond its ideal bound due to solver tolerance.
    # It is valid to request the measured pose unchanged.
    if limits and any(
        (x < lo - 1e-5 or x > hi + 1e-5) and abs(x - y) > 1e-5
        for x, y, (lo, hi) in zip(joints, measured, limits)
    ):
        raise ValueError("Commanded joint target outside its published limits")
    vel = vector(value.get("base_velocity", [0, 0, 0]), 3, "base_velocity")
    if math.hypot(*vel[:2]) > MAX_LINEAR + 1e-9 or abs(vel[2]) > MAX_YAW + 1e-9:
        raise ValueError("Commanded base velocity exceeds the public envelope")
    return dict(joints=joints, base_velocity=vel, done=done)


class Episode:
    def __init__(self, spec, task, seed, out):
        self.spec = spec
        self.task = load_catalog()[task] if isinstance(task, str) else task
        self.seed = seed
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if any(self.out.iterdir()):
            raise FileExistsError(f"Episode directory must be empty: {self.out}")
        self.rng = random.Random(seed)
        self.frames = []
        self.last = None
        self.t = 0.0
        self.steps = 0
        self.last_action = None
        self.last_physics = -1.0
        self.floor_windows = {}
        self.thermal_states = None
        self.seasoning_state = None
        self.water_state = None
        self.final_physics = None
        self.dropped = {}
        self.drop_count = 0
        self.trail = None
        self.actions = None
        self.episode_id = f"{spec['run_id']}/{self.task['id']}/{seed}"
        self.model_episode_id = hashlib.sha256(self.episode_id.encode()).hexdigest()

    def reset(self, joint_names, initial_q, base_pose, joint_limits=None):
        self.names = list(joint_names)
        q = vector(list(initial_q), len(self.names), "initial_q")
        base = vector(list(base_pose), 3, "base_pose")
        self.limits = (
            [vector(list(pair), 2, "joint limits") for pair in joint_limits]
            if joint_limits is not None
            else None
        )
        if self.limits and (len(self.limits) != len(q) or any(lo > hi for lo, hi in self.limits)):
            raise ValueError("Invalid joint limits")
        save(
            self.out / "manifest.json",
            dict(
                protocol=PROTOCOL,
                fingerprint=self.spec["fingerprint"],
                episode_id=self.episode_id,
                model_episode_id=self.model_episode_id,
                task=self.task["id"],
                seed=self.seed,
                instruction=self.task["instruction"],
                model=self.spec["model_name"],
                joint_names=self.names,
                joint_limits=self.limits,
                initial_q=q,
                initial_base=base,
                control_hz=self.spec["control_hz"],
                settle_seconds=self.spec["settle_seconds"],
            ),
        )
        self.trail = gzip.open(self.out / "physics.jsonl.gz", "wt", encoding="utf-8")
        self.actions = (self.out / "actions.jsonl").open("w", encoding="utf-8")

    def drops(self, t, physics):
        """Count sustained floor drops and subsequent supported recoveries, by body ID."""
        changes = []
        if not physics or not {"support", "bodies", "touched"} <= physics.keys():
            return changes
        bodies = physics["bodies"]
        parents = {}
        for child, parent in physics["support"]:
            if child in bodies:
                parents.setdefault(child, set()).add(parent)
        touched = set(physics["touched"])
        destinations = {
            "TableA",
            "TableB",
            "Board",
            "Shelf",
            "Sink",
            "Trivet",
            "Plate",
            "Pot",
            "BowlLarge",
            "BowlSmall",
            "WashBasin",
            "SeasoningTray",
            "SugarJar",
        }
        for name in bodies:
            load = parents.get(name, set())
            floor = any("floor" in parent.lower() for parent in load)
            stable = name not in touched and bodies[name][3] < 0.025 and bodies[name][4] < 0.35
            condition = ("floor" if floor else "rest" if load & destinations else "") if stable else ""
            previous, start = self.floor_windows.get(name, ("", t))
            if condition != previous:
                start = t
            self.floor_windows[name] = condition, start
            if condition and t - start >= 0.2:
                if condition == "floor" and name not in self.dropped:
                    self.drop_count += 1
                    uid = f"floor-drop/{name}/{self.drop_count}"
                    self.dropped[name] = uid
                    changes.append(dict(id=uid, phase="open"))
                elif condition == "rest" and name in self.dropped:
                    changes.append(dict(id=self.dropped.pop(name), phase="recover"))
        return changes

    def observe(self, t, criterion_values, physics=None):
        t = float(t)
        if not math.isfinite(t) or (self.last is None and t != 0) or (self.last and t <= self.t):
            raise ValueError(f"Invalid physical timestamp {t} after {self.t}")
        self.t = t
        values = dict(criterion_values)
        ids = {c["id"] for c in self.task["criteria"]}
        if set(values) != ids or any(v is not None and type(v) is not bool for v in values.values()):
            raise ValueError("Invalid physical criteria for " + self.task["id"])
        incidents = self.drops(t, physics)
        changed = self.last is None or self.last["values"] != values or bool(incidents)
        self.last = dict(t=t, values=values)
        if incidents:
            self.last["incidents"] = incidents
        if changed or t - self.frames[-1]["t"] >= 0.5:
            self.frames.append(self.last)
        thermal = (physics or {}).get("thermal")
        thermal_states = (
            (thermal["stove_on"], {k: v["state"] for k, v in thermal["items"].items()}) if thermal else None
        )
        transition = thermal_states != self.thermal_states or bool((physics or {}).get("cuts"))
        self.thermal_states = thermal_states
        station = (physics or {}).get("seasoning")
        # Flow mass is integrated per substep. Short grips and lid/cube
        # transitions also belong in the private trail for every task.
        station_state = None if station is None else tuple(station.get(k) for k in (
            "held_ids", "salt_lifted", "salt_in_tray", "flowing", "lid_seated", "jar_open",
            "lid_reclosed", "jar_ids", "picked_ids", "pot_ids", "deposited_ids"))
        transition |= station_state != self.seasoning_state or bool(station and station.get("flowing"))
        self.seasoning_state = station_state
        water = (physics or {}).get("water")
        water_state = None if water is None else tuple(water.get(k) for k in (
            "bowl_ml", "pot_ml", "spilled_ml", "attempts", "first_attempt_success", "recovered", "pouring"))
        transition |= water_state != self.water_state
        self.water_state = water_state
        self.final_physics = physics
        if physics is not None and (changed or transition or t - self.last_physics >= 0.099999):
            self.write_physics(t, physics)

    def write_physics(self, t, physics):
        self.trail.write(json.dumps(dict(t=t, facts=physics), ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")) + "\n")
        self.last_physics = t

    def action(self, rgb_jpeg_bytes, joints, base_pose, operator_jpeg_bytes=None):
        if self.last is None:
            raise ValueError("Observe the physical reset before inference")
        measured = vector(list(joints), len(self.names), "joints")
        image = bytes(rgb_jpeg_bytes)
        step_seed = self.rng.randrange(2**31)
        obs = dict(
            protocol=PROTOCOL,
            episode_id=self.model_episode_id,
            reset=self.steps == 0,
            instruction=self.task["instruction"],
            episode_seed=self.seed,
            step_seed=step_seed,
            step=self.steps,
            t=self.t,
            dt=1 / self.spec["control_hz"],
            joint_names=self.names,
            joints=measured,
            joint_limits=self.limits,
            base_pose=vector(list(base_pose), 3, "base_pose"),
            base_velocity_limits=[MAX_LINEAR, MAX_YAW],
            rgb=base64.b64encode(image).decode("ascii"),
            rgb_encoding="jpeg",
            operator_rgb=(base64.b64encode(operator_jpeg_bytes).decode("ascii") if operator_jpeg_bytes is not None else None),
            previous_action=self.last_action,
        )
        request = Request(
            self.spec["endpoint"],
            data=json.dumps(obs, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.spec["timeout"]) as response:
                raw = response.read(128 * 1024 + 1)
        except HTTPError as exc:
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code}: {exc.read(500)!r}") from exc
        if len(raw) > 128 * 1024:
            raise ValueError("Model response exceeds 128 KiB")
        result = validate_action(json.loads(raw), measured, self.limits)
        name = f"rgb-{self.steps:05}.jpg"
        (self.out / name).write_bytes(image)
        obs.pop("rgb")
        obs.pop("operator_rgb", None)
        self.actions.write(
            json.dumps(
                dict(
                    step=self.steps,
                    observation=obs,
                    action=result,
                    image=name,
                    sha256=hashlib.sha256(image).hexdigest(),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        self.actions.flush()
        self.last_action = result
        self.steps += 1
        return result

    def close(self):
        if self.trail:
            self.trail.close()
        if self.actions:
            self.actions.close()

    def finish(self, reason):
        if not self.frames or self.steps < 1:
            raise RuntimeError("Cannot complete an episode without physical frames and decisions")
        if self.frames[-1]["t"] != self.t:
            self.frames.append(self.last)
        if self.final_physics is not None and self.last_physics != self.t:
            self.write_physics(self.t, self.final_physics)
        self.close()
        episode = dict(task=self.task["id"], ended=True, frames=self.frames)
        score = evaluate(self.task, episode)
        with gzip.open(self.out / "episode.json.gz", "wt", encoding="utf-8") as f:
            json.dump(episode, f, ensure_ascii=False, allow_nan=False)
        receipt = dict(
            episode_id=self.episode_id,
            decisions=self.steps,
            reason=reason,
            initial=self.frames[0]["values"],
            final=score["final"],
            evidence_sha256={
                f: file_sha(self.out / f) for f in ("episode.json.gz", "physics.jsonl.gz", "actions.jsonl")
            },
        )
        save(self.out / "result.json", receipt)
        return receipt
