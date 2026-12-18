"""Private, per-physics-step shape contacts from PhysX, expressed in kitchen coordinates."""

from itertools import product
import json
import math
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
RIG = "/World/KitchenFrame/BenchmarkDock"
WORLD = "/World/KitchenFrame"
PROPS = WORLD + "/Props/"
GEOMETRY = RIG + "/L1/SDKModel/Geometry/"
FRIDGE = WORLD + "/KitchenCorner/Workstations/MiniFridge/Asset/"
SOURCE_CONTACTS = "https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physx/docs/dev_guide/contact_reports.html"


class ActiveContacts:
    """Track found/persistent/lost collider pairs, including sleeping pairs."""

    def __init__(self, origin, ex, ey):
        self.origin = np.asarray(origin, dtype=float)
        self.axes = np.array([ex, ey, np.cross(ex, ey)])
        self.pairs = {}
        self.headers = 0
        self.events = {}

    def ingest(self, headers, data, decode, stage_id):
        batch = {}
        for header in headers:
            if stage_id is not None and int(header.stage_id) != stage_id:
                continue
            self.headers += 1
            a, b = decode(header.collider0), decode(header.collider1)
            if not a.startswith("/") or not b.startswith("/"):
                raise ValueError("unresolved PhysX collider identity")
            key = tuple(sorted((a, b)))
            kind = getattr(header.type, "name", str(header.type)).split(".")[-1]
            self.events[kind] = self.events.get(kind, 0) + 1
            if kind == "CONTACT_LOST":
                self.pairs.pop(key, None)
                batch.pop(key, None)
                continue
            if kind not in ("CONTACT_FOUND", "CONTACT_PERSIST", "CONTACT_PERSISTS"):
                raise ValueError("unknown contact event " + kind)
            rows = batch.setdefault(key, [])
            start = int(header.contact_data_offset)
            for i in range(start, start + int(header.num_contact_data)):
                p = data[i]
                normal = self.axes @ np.asarray(p.normal, dtype=float)
                point = self.axes @ (np.asarray(p.position, dtype=float) - self.origin)
                impulse = float(np.linalg.norm(np.asarray(p.impulse, dtype=float)))
                # Some bindings omit signed separation. Preserve unavailable values as null.
                separation = getattr(p,"separation",None)
                if separation is not None:
                    separation = float(separation)
                    if not math.isfinite(separation):
                        raise ValueError("non-finite contact separation")
                if not (
                    np.isfinite(point).all() and np.isfinite(normal).all() and math.isfinite(impulse)
                ):
                    raise ValueError("non-finite PhysX contact")
                rows.append(
                    dict(
                        a=a,
                        b=b,
                        actor0=decode(header.actor0),
                        actor1=decode(header.actor1),
                        point=point.tolist(),
                        normal=normal.tolist(),
                        impulse=impulse,
                        separation_m=separation,
                    )
                )
        self.pairs.update(batch)

    def snapshot(self):
        return [r.copy() for pair in sorted(self.pairs) for r in self.pairs[pair]]


def semantic_path(path, point, overrides):
    if path in overrides:
        return overrides[path]
    parts = path.strip("/").split("/")
    if "Props" in parts:
        i = parts.index("Props")
        name = parts[i + 1]
        if name == "Knife_B":
            for section in ("Blade", "Handle"):
                if section in parts[i + 2 :]:
                    return name + "." + section.lower()
        return name
    for station, top in [("TableA", 0.85), ("TableB", 0.85), ("CuttingBoard", 0.876)]:
        if station in parts:
            return station if abs(point[2] - top) < 0.012 else f"fixture.{station}.substructure"
    if "interior_shelf" in parts:
        return "FridgeShelf"
    if "MiniFridge" in parts and "door" in parts:
        return "FridgeDoor.panel"
    if "/Chassis/" in path or "/AssemblyAdapter" in path:
        return "robot.base"
    return "fixture." + path


def robot_part(name):
    return name.startswith(("left.", "right.", "robot."))


def physical_contact(point):
    """A separated, unloaded solver candidate is proximity evidence only."""
    gap = point.get("separation_m")
    return gap is None or gap <= 0.0 or point["impulse"] > 0.0


def contact_violations(pairs):
    errors = set()
    for a, b in pairs:
        body_a, body_b = robot_part(a), robot_part(b)
        if body_a and body_b:
            # Same-link colliders and neighbouring links are suppressed by the SDK.
            if a != b:
                errors.add("forbidden_robot_self_contact")
        elif a.startswith("robot.") or b.startswith("robot."):
            errors.add("forbidden_arm_or_chassis_contact")
    return sorted(errors)


def candidate_pad(vertices, link_name):
    """Fit a candidate inner distal pad from the rigid-local SDK mesh vertices."""
    pts = np.asarray(vertices, dtype=float)
    sign = 1.0 if link_name.endswith("_right_finger") else -1.0
    distal = pts[pts[:, 2] >= pts[:, 2].max() - 0.021]
    face = distal[distal[:, 1] * sign >= (distal[:, 1] * sign).max() - 0.0025]
    if len(face) < 3:
        return None
    lo, hi = face.min(axis=0), face.max(axis=0)
    half = (hi - lo) * 0.5
    if min(half[0], half[2]) < 0.001:
        return None
    return dict(
        center=((hi + lo) * 0.5).tolist(),
        normal=[0, sign, 0],
        u=[1, 0, 0],
        half=[float(half[0]), float(half[2])],
        tolerance=0.004,
    )


def hand_models(stage, meta, calibration):
    from pxr import Gf, UsdGeom

    xf = UsdGeom.XformCache()
    models, aliases = {}, {}
    for side in ("left", "right"):
        for link, label in [
            (f"xarm_{side}_link7", "palm"),
            (f"xarm_{side}_right_finger", "finger1"),
            (f"xarm_{side}_left_finger", "finger2"),
        ]:
            body_path = RIG + meta["rigid_links"][link]
            rigid = stage.GetPrimAtPath(body_path)
            rigid_from_world = xf.GetLocalToWorldTransform(rigid).GetInverse()
            hand = f"xarm_{side}_hand_collision"
            children = [
                RIG + p
                for p in meta["collision_paths"]
                if p.rsplit("/", 2)[0] == meta["rigid_links"][link]
                and (label != "palm" or hand in p.split("/"))
            ]
            if not children:
                raise ValueError("Missing SDK hand collision shape for " + link)
            all_points = []
            envelope = []
            for path in children:
                prim = stage.GetPrimAtPath(path)
                mesh = UsdGeom.Mesh(prim)
                if not mesh or not mesh.GetPointsAttr().Get():
                    raise ValueError("Missing collision mesh vertices: " + path)
                transform = xf.GetLocalToWorldTransform(prim) * rigid_from_world
                pts = np.array([transform.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()])
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                envelope.extend([list(c) for c in product(*zip(lo, hi))])
                all_points.extend(pts)
                aliases[path] = link
            spec = dict(role=side + "." + label, vertices=envelope)
            if label != "palm":
                pad = calibration.get("pad_patches", {}).get(link) or candidate_pad(all_points, link)
                if pad:
                    spec["pad"] = pad
            models[link] = spec
    # Attribute arm geometry separately from the hand collision carried by link7.
    for p in meta["collision_paths"]:
        full = RIG + p
        if full not in aliases:
            body = p.rsplit("/", 2)[0].rsplit("/", 1)[-1]
            aliases[full] = "robot." + (body if body.startswith("xarm_") else "base")
    return models, aliases


class EvidenceRecorder:
    """Subscribe before scene reset; sample settled tick 0 and each subsequent physics step."""

    def __init__(self, stage, manifest, *, physics=None, calibration=None):
        self.stage, self.manifest, self.physics = stage, manifest, physics
        self.calibration = calibration or {}
        self.subscription = None
        self.hand_geometry = {}
        self.aliases = {}
        self.last_raw = None
        self._stage_id = None
        self._last_time = None
        self._last_angle = None
        self._reported = []
        self._errors = []
        self._oriented = False
        self._qualified_pad = False
        self._has_states = False
        self._door_measured = False
        self._has_tick = False
        self._clock_ok = True
        self.begin_episode()

    def begin_episode(self):
        f = self.manifest["frame"]
        self.stream = ActiveContacts(f["origin_world_m"], f["ex"], f["ey"])
        self.last_raw = None
        self._errors = []
        self._last_time = None
        self._last_angle = None
        self._has_tick = self._has_states = self._door_measured = self._oriented = False
        self._clock_ok = True

    def subscribe(self):
        if self.subscription is not None:
            raise RuntimeError("evidence already subscribed")
        from pxr import PhysxSchema, PhysicsSchemaTools, UsdPhysics
        import omni.usd
        from omni.physx import get_physx_simulation_interface

        self._stage_id = int(omni.usd.get_context().get_stage_id())
        meta = json.loads((BENCH / "robot/asset.json").read_text())
        self.hand_geometry, self.aliases = hand_models(self.stage, meta, self.calibration)
        self.aliases.update(self.calibration.get("collider_ids", {}))
        patches = self.calibration.get("pad_patches", {})
        self._qualified_pad = bool(
            self.calibration.get("pad_patches_verified")
            and all(n in patches for n in self.hand_geometry if n.endswith("_finger"))
        )
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if path.startswith((PROPS, GEOMETRY, FRIDGE)) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                report = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                report.CreateThresholdAttr(0)
                self._reported.append(path)
        needed = [PROPS + name for name in self.manifest["objects"]]
        needed.extend(RIG + p for p in meta["rigid_links"].values())
        if set(needed) - set(self._reported):
            raise RuntimeError(
                "Missing contact reporters: " + str(sorted(set(needed) - set(self._reported)))
            )
        self._decode = lambda v: str(PhysicsSchemaTools.intToSdfPath(v))
        iface = self.physics or get_physx_simulation_interface()
        self.subscription = iface.subscribe_contact_report_events(self._receive)

    def _receive(self, headers, data, *extra):
        try:
            self.stream.ingest(headers, data, self._decode, self._stage_id)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            if message not in self._errors:
                self._errors.append(message)

    @property
    def capabilities(self):
        contacts = bool(self.stream.headers and self._reported and not self._errors and self._clock_ok)
        # Confirm normal convention AND a nonzero measured load at a known support.
        return dict(
            contact_shapes=contacts,
            support_contacts=contacts and self._oriented,
            rigid_geometry=self._has_states,
            rigid_twist=self._has_states,
            hand_relative_speed=self._has_states,
            safety_monitor=contacts and self._has_states,
            pad_patches=self._qualified_pad,
            blade_reference=self._has_states,
            passive_door=self._door_measured,
        )

    @property
    def diagnostics(self):
        return dict(
            subscription="omni.physx.subscribe_contact_report_events",
            headers=self.stream.headers,
            event_counts=dict(self.stream.events),
            reporting_bodies=list(self._reported),
            callback_errors=self._errors[:],
            cad_hand_geometry=self.hand_geometry,
            pad_patches_verified=self._qualified_pad,
            handle_shape_verified=bool(self.calibration.get("handle_shape_verified")),
            basin_bottom_verified=bool(self.calibration.get("basin_bottom_verified")),
            normal_load_observed=self._oriented,
            contact_rule="signed separation <= 0 or positive impulse; missing separation retains legacy candidates",
            contact_rule_version="physical-contact-v2",
            contact_state="Found/Persist replace pair samples; Lost removes; sleeping pairs retained",
            source=SOURCE_CONTACTS,
        )

    def sample(self, tick, time_s, objects, links, door_angle_deg=None, door_speed_deg_s=None):
        from scoring.live import make_frame

        time_s = float(time_s)
        if self._has_tick and (
            tick != self._last_tick + 1 or abs((time_s - self._last_time) - 1 / 60) > 1e-4
        ):
            self._clock_ok = False
            raise ValueError("Missing or nonmonotonic 60 Hz physics evidence")
        states = {}
        for name, st in {**objects, **links}.items():
            states[name] = dict(
                xyz=st["position_m"],
                quat_xyzw=st["orientation_xyzw"],
                lin=st["linear_velocity_m_s"],
                ang=st["angular_velocity_rad_s"],
            )
            if "com_position_m" in st:
                states[name]["com_xyz"] = st["com_position_m"]
        raw = self.stream.snapshot()
        pairs = []
        actual = []
        for p in raw:
            p["a_id"] = semantic_path(p["a"], p["point"], self.aliases)
            p["b_id"] = semantic_path(p["b"], p["point"], self.aliases)
            p["physical_contact"] = physical_contact(p)
            if not p["physical_contact"]:
                continue
            actual.append(p)
            a, b = p["a_id"], p["b_id"]
            if p["impulse"] > 0:
                for prop, support, nz in ((a, b, p["normal"][2]), (b, a, -p["normal"][2])):
                    if (
                        prop in objects
                        and support in ("TableA", "TableB", "CuttingBoard", "FridgeShelf")
                        and nz > 0.85
                        and objects[prop]["position_m"][2] >= p["point"][2] - 0.003
                    ):
                        self._oriented = True
            pairs.append(tuple(self.hand_geometry.get(n, {}).get("role", n) for n in (a, b)))
        violations = contact_violations(pairs)
        door = None
        if door_angle_deg is not None:
            angle = math.radians(float(door_angle_deg))
            if door_speed_deg_s is not None:
                speed = math.radians(float(door_speed_deg_s))
                door = dict(angle=angle, speed=speed)
                self._door_measured = True
            elif self._last_angle is not None:
                door = dict(angle=angle, speed=(angle - self._last_angle) / (time_s - self._last_time))
            self._last_angle = angle
        self.last_raw = dict(tick=tick, time_s=time_s, contacts=raw)
        frame = make_frame(
            tick,
            states,
            actual,
            door,
            self.manifest,
            hand_geometry=self.hand_geometry,
            violations=violations,
            collider_ids=self.aliases,
        )
        for name, body in frame["objects"].items():
            if self.manifest["task_id"] in ("S1", "S2") and name in ("Cup_A1", "Cup_A2"):
                # Keep all points and contacts. Basin-bottom geometry needs its own calibration.
                if any(
                    r.startswith("fixture.") and ("Floor" in r or "floor" in r)
                    for r in body["supports"]
                ):
                    frame["violations"].append("dropped:" + name)
            elif max(p[2] for p in body["vertices"]) < 0.81:
                frame["violations"].append("dropped:" + name)
        self._has_states = self._has_tick = True
        self._last_tick, self._last_time = tick, time_s
        return frame

    def close(self):
        sub = self.subscription
        self.subscription = None
        if sub is not None and hasattr(sub, "unsubscribe"):
            sub.unsubscribe()
