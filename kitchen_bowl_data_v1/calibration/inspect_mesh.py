"""Read-only survey of the composed kitchen mesh in the task coordinate frame."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
KITCHEN = ROOT / "kitchen_design_v1"
W = "/World/KitchenFrame/KitchenCorner/Workstations/"
SINK = W + "Sink/Asset/"
FRIDGE = W + "MiniFridge/Asset/"


def mesh_geometry(prim, xf, inv):
    mesh = UsdGeom.Mesh(prim)
    if mesh:
        vertices = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        offsets = np.cumsum(mesh.GetFaceVertexCountsAttr().Get())
        faces = np.split(indices, offsets[:-1])
        triangles = np.asarray(
            [[face[0], face[i], face[i + 1]] for face in faces for i in range(1, len(face) - 1)]
        )
    else:
        from itertools import product

        vertices = (
            np.asarray(list(product(*([(-0.5, 0.5)] * 3)))) * UsdGeom.Cube(prim).GetSizeAttr().Get()
        )
        triangles = None
    verts = (
        np.c_[vertices, np.ones(len(vertices))] @ np.array(xf.GetLocalToWorldTransform(prim) * inv)
    )[:, :3]
    return verts, triangles


def vertical_ray(tri, x, y):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
    valid = abs(det) > 1e-14
    tx = x - a[:, 0]
    ty = y - a[:, 1]
    u = np.divide(tx * ac[:, 1] - ty * ac[:, 0], det, out=np.zeros(len(det)), where=valid)
    v = np.divide(ab[:, 0] * ty - ab[:, 1] * tx, det, out=np.zeros(len(det)), where=valid)
    hit = valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    return max((a[:, 2] + u * ab[:, 2] + v * ac[:, 2])[hit], default=None)


def survey():
    stage = Usd.Stage.Open(str(KITCHEN / "scene/kitchen.usda"))
    xf = UsdGeom.XformCache()
    inv = xf.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/KitchenFrame")).GetInverse()
    boxes = {}
    shapes = {}
    for p in stage.Traverse():
        path = str(p.GetPath())
        if not path.startswith((SINK, FRIDGE)) or not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        verts, tris = mesh_geometry(p, xf, inv)
        boxes[path] = [verts.min(0).tolist(), verts.max(0).tolist()]
        if path.startswith(SINK) and tris is not None:
            shapes[path] = verts[tris]
    layer_paths = {l.realPath for l in stage.GetUsedLayers() if l.realPath}
    asset_hashes = {
        str(Path(s).relative_to(ROOT)): hashlib.sha256(Path(s).read_bytes()).hexdigest()
        for s in sorted(layer_paths)
        if str(ROOT) in s and any(w in s for w in ("Sink054", "D00201", "scene/workstations.usda"))
    }
    x_grid = np.arange(0.625, 1.136, 0.035)
    y_grid = np.arange(3.125, 3.976, 0.035)
    grid = []
    for y in y_grid:
        row = []
        for x in x_grid:
            hits = [
                (z, k.split("/")[-1])
                for k, tri in shapes.items()
                if (z := vertical_ray(tri, x, y)) is not None
            ]
            row.append(None if not hits else [round(max(hits)[0], 5), max(hits)[1]])
        grid.append(row)
    walls = {
        n: boxes[FRIDGE + "body/CollisionProxies/" + n]
        for n in ["LeftWall", "RightWall", "BackWall", "TopWall", "BottomWall"]
    }
    shelf = boxes[FRIDGE + "interior_shelf/Colliders/Collider_0"]
    x0 = walls["RightWall"][1][0]
    x1 = walls["LeftWall"][0][0]
    y0 = walls["BackWall"][1][1]
    y1 = walls["LeftWall"][1][1]
    z0 = walls["BottomWall"][1][2]
    z1 = walls["TopWall"][0][2]
    # Actual clearance region spans the complete cabinet doorway including the space below the shelf.
    cavity = {
        "center": [(x0 + x1) * 0.5, (y0 + y1) * 0.5],
        "half": [(x1 - x0) * 0.5, (y1 - y0) * 0.5],
        "yaw": 0.0,
        "z": [z0, z1],
    }
    joint = UsdPhysics.RevoluteJoint.Get(stage, FRIDGE + "Joints/door_hinge")
    body = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
    local_to_kitchen = xf.GetLocalToWorldTransform(body) * inv
    hinge = list(local_to_kitchen.Transform(joint.GetLocalPos0Attr().Get()))
    return dict(
        units="m, kitchen-layout",
        source_sha256=asset_hashes,
        active_collider_bounds=boxes,
        fridge_cavity=cavity,
        front_y=y1,
        shelf_top=shelf[1][2],
        hinge_point=hinge,
        hinge_limits_deg=[joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()],
        sink_ray_grid={"x": x_grid.tolist(), "y": y_grid.tolist(), "uppermost_surface": grid},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(survey(), indent=2) + "\n")
