"""Convert one complete PhysX tick into private scoring evidence in kitchen coordinates."""

import math
from functools import lru_cache
from itertools import product

import numpy as np

from .scorer import names, number, require


def vec(value, n):
    a = np.asarray(value, dtype=float)
    require(a.shape == (n,) and np.isfinite(a).all(), f"expected finite {n}-vector")
    return a


def rotation(q):
    x, y, z, w = vec(q, 4)
    require(abs(np.linalg.norm([x, y, z, w]) - 1) < 0.001, "invalid rigid rotation")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Rigid:
    def __init__(self, record):
        self.origin = vec(record["xyz"], 3)
        self.r = rotation(record["quat_xyzw"])
        self.reference = vec(record.get("com_xyz", self.origin), 3)
        self.v = vec(record["lin"], 3)
        self.w = vec(record["ang"], 3)

    def world(self, points):
        return np.asarray(points) @ self.r.T + self.origin

    def velocity(self, points):
        return self.v + np.cross(self.w, points - self.reference)


def cuboid(size, center=(0.0, 0.0, 0.0)):
    return np.asarray(list(product((-1, 1), repeat=3))) * np.asarray(size) * 0.5 + center


def ring(radius, height, *, enclose=False):
    # Match the 32 vertices cooked by runtime.scene.convex_round_colliders.
    # Only the analytic sphere uses circumscribed latitude rings.
    n = 32
    a = (np.arange(n) + (0.5 if enclose else 0.0)) * (2 * math.pi / n)
    r = radius / math.cos(math.pi / n) if enclose else radius
    return np.column_stack((r * np.cos(a), r * np.sin(a), np.full(n, height)))


@lru_cache(maxsize=None)
def geometry(name):
    # Authored children of kitchen_design_v1/scene/props.usda in parent rigid frame.
    cylinders = {
        "WaterBottle_A": (0.031, 0.30),
        "Cup_A1": (0.0375, 0.10),
        "Cup_A2": (0.0375, 0.10),
        "Bowl_A1": (0.10, 0.09),
        "Bowl_A2": (0.10, 0.09),
        "PrepBowl_B": (0.10, 0.09),
        "Plate_A1": (0.13, 0.02),
        "Cucumber_B": (0.02, 0.15),
        "Carrot_B": (0.02, 0.12),
        "FridgeBottle_A": (0.024, 0.152),
        "FridgeBottle_B": (0.024, 0.152),
    }
    boxes = {"StorageBox_A": (0.189, 0.110, 0.261), "FridgeBox_A": (0.105, 0.108, 0.207)}
    axis = [0.0, 0.0, 1.0]
    if name in cylinders:
        radius, height = cylinders[name]
        base = ring(radius, -height / 2)
        top = [[0.0, 0.0, height / 2]] if name == "Carrot_B" else ring(radius, height / 2)
        verts = np.vstack((base, top))
    elif name in boxes:
        verts = cuboid(boxes[name])
        base = verts[verts[:, 2] == verts[:, 2].min()]
    elif name == "Knife_B":
        blade = cuboid((0.03, 0.18, 0.004), (0, 0.09, 0.002))
        handle = cuboid((0.03, 0.11, 0.02), (0, -0.055, 0.010))
        verts = np.vstack((blade, handle))
        base = verts[verts[:, 2] == 0.0]
        axis = [0.0, -1.0, 0.0]
    elif name == "Tomato_B":
        # Circumscribed latitude rings around the sphere.
        d = math.pi / 8
        r = 0.035 / math.cos(d / 2)
        sections = [
            ring(r * math.cos(p), r * math.sin(p), enclose=True)
            for p in (np.arange(8) + 0.5) * d - math.pi / 2
        ]
        verts = np.vstack(sections)
        base = sections[0]
    else:
        raise ValueError(f"unknown source collision geometry {name}")
    return verts, base, np.array(axis)


def classify(path, point, states, transforms, hands, props, overrides, point_alias=None):
    # Explicit collider paths override generic cabinet/room names. Raw rigid link
    # overrides still pass through the per-contact pad patch test.
    key = point_alias if point_alias is not None else overrides.get(path)
    parts = path.strip("/").split("/")
    if key is None:
        key = next((v for v in reversed(parts) if v in hands or v in props), None)
    if key in hands:
        spec = hands[key]
        role = spec["role"]
        pad = spec.get("pad")
        if pad:
            require(role.endswith(("finger1", "finger2")), "pad attached to non-finger")
            normal, u = vec(pad["normal"], 3), vec(pad["u"], 3)
            require(
                abs(np.linalg.norm(normal) - 1) < 0.001
                and abs(np.linalg.norm(u) - 1) < 0.001
                and abs(np.dot(u, normal)) < 0.001,
                "invalid finger pad basis",
            )
            local = (point - transforms[key].origin) @ transforms[key].r - vec(pad["center"], 3)
            half = vec(pad["half"], 2)
            tol = number(pad["tolerance"])
            require(min(half) > 0 and tol >= 0, "invalid finger pad patch")
            if (
                abs(np.dot(local, normal)) <= tol
                and abs(np.dot(local, u)) <= half[0]
                and abs(np.dot(local, np.cross(normal, u))) <= half[1]
            ):
                return role.replace(".finger", ".pad")
        return role
    if key in props:
        if key == "Knife_B":
            for section in ("Blade", "Handle"):
                if section in parts:
                    return key + "." + section.lower()
        return key
    if key is not None:
        return key
    for fixture in ("TableA", "TableB", "CuttingBoard"):
        if fixture in parts:
            return fixture
    if "interior_shelf" in parts:
        return "FridgeShelf"
    if "MiniFridge" in parts and "door" in parts:
        return "FridgeDoor.panel"
    if any(s.startswith("xarm_") or s in states for s in parts):
        return "robot." + next((s for s in reversed(parts) if s.startswith("xarm_") or s in states), "body")
    return "fixture." + path


def make_frame(tick, states, contacts, door, manifest, *, hand_geometry, violations, collider_ids=None):
    """Use link-origin poses and measured twists. All coordinates/velocities in kitchen axes.

    Contact normals point from b to a. Contact points are the complete ACTIVE set.
    hand_geometry link vertices/pad patches are rigid-link LOCAL. See README.md.
    """
    require(type(tick) is int and tick >= 0, "invalid physics tick")
    names(violations)
    require(isinstance(contacts, list), "required complete contact snapshot")
    ids = manifest["objects"]
    overrides = collider_ids or {}
    transforms = {name: Rigid(states[name]) for name in (*ids, *hand_geometry)}
    hands = {}
    palms = {}
    for side in ("left", "right"):
        vertices = []
        roles = []
        for name, spec in hand_geometry.items():
            role = spec["role"]
            if not role.startswith(side + "."):
                continue
            roles.append(role.split(".")[1])
            pts = np.asarray(spec["vertices"], dtype=float)
            require(
                pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 3 and np.isfinite(pts).all(),
                "missing hand collision vertices",
            )
            vertices.extend(transforms[name].world(pts).tolist())
            if role == side + ".palm":
                palms[side] = transforms[name]
        require(sorted(roles) == ["finger1", "finger2", "palm"], f"incomplete {side} hand")
        hands[side] = {"vertices": vertices}
    objects = {}
    for name in ids:
        rigid = transforms[name]
        local_verts, local_base, axis = geometry(name)
        verts = rigid.world(local_verts)
        base = rigid.world(local_base)
        velocities = rigid.velocity(verts)
        relative = {
            side: float(np.linalg.norm(velocities - palm.velocity(verts), axis=1).max())
            for side, palm in palms.items()
        }
        # Use a single rigid reference for C's controlled downstroke and directional handle end.
        body = dict(
            position=rigid.origin.tolist(),
            axis=(rigid.r @ axis).tolist(),
            vertices=verts.tolist(),
            base=base.tolist(),
            speed=float(np.linalg.norm(rigid.v)),
            angular_speed=float(np.linalg.norm(rigid.w)),
            supports=[],
            base_supports=[],
            relative_speed=relative,
        )
        if name == "Knife_B":
            body["blade_ref"] = rigid.world([0, 0.09, 0]).tolist()
        objects[name] = body
    pairs = []
    for p in contacts:
        point = vec(p["point"], 3)
        normal = vec(p["normal"], 3)
        require(abs(np.linalg.norm(normal) - 1) < 0.01, "invalid contact normal")
        impulse = number(p["impulse"])
        require(impulse >= 0, "negative contact impulse magnitude")
        a, b = [
            classify(p[key], point, states, transforms, hand_geometry, ids, overrides, p.get(key + "_id"))
            for key in ("a", "b")
        ]
        pairs.append(dict(a=a, b=b, point=point.tolist()))
        for entity, support, nz in ((a, b, normal[2]), (b, a, -normal[2])):
            name = entity.split(".")[0]
            if (
                name not in objects
                or nz < 0.5
                or impulse <= 0
                or support.startswith(("left.pad", "right.pad"))
            ):
                continue
            supporting = support.split(".")[0] if support.split(".")[0] in ids else support
            body = objects[name]
            if supporting not in body["supports"]:
                body["supports"].append(supporting)
            rigid = transforms[name]
            local = (point - rigid.origin) @ rigid.r
            # z proximity to the material base excludes side support and upside-down contacts.
            z_base = geometry(name)[1][0, 2]
            if abs(local[2] - z_base) <= 0.003 and supporting not in body["base_supports"]:
                body["base_supports"].append(supporting)
    result = dict(tick=tick, objects=objects, hands=hands, contacts=pairs, violations=list(violations))
    if door is not None:
        result["door"] = dict(angle=number(door["angle"]), speed=number(door["speed"]))
    return result
