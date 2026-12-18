"""Read vendor USDs without modifying them; write a dated asset inspection.

Run with a Python interpreter containing usd-core (pxr).
This checks authored structure and bounds, not PhysX runtime behavior.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
BASE = WORKSPACE / "legacy_navigation/assets/lightwheel/Collected_KichenRoom"
ASSETS = {
    "large_refrigerator": "Refrigerator001/Refrigerator001.usd",
    "sink_basin": "Sink054/Sink054.usd",
    "square_table": "Table049/Table049.usd",
    "cutting_board": "InteractiveAsset/SM_P_Choppingboard_01/Collected_SM_P_Choppingboard_01/SM_P_Choppingboard_01.usd",
}


def inspect(name, relative_path):
    path = BASE / relative_path
    stage = Usd.Stage.Open(str(path))
    units = UsdGeom.GetStageMetersPerUnit(stage)
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "render", "proxy"]
    ).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    joints, bodies = [], []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            joints.append({
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "enabled": joint.GetJointEnabledAttr().Get(),
                "axis": prim.GetAttribute("physics:axis").Get(),
                "lower_limit": prim.GetAttribute("physics:lowerLimit").Get(),
                "upper_limit": prim.GetAttribute("physics:upperLimit").Get(),
                "body0": [str(t) for t in joint.GetBody0Rel().GetTargets()],
                "body1": [str(t) for t in joint.GetBody1Rel().GetTargets()],
            })
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append({
                "path": str(prim.GetPath()),
                "enabled": UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get(),
            })
    return {
        "id": name,
        "path": str(path.relative_to(WORKSPACE)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "meters_per_unit": units,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "bounds_min_m": [v * units for v in bounds.GetMin()],
        "bounds_max_m": [v * units for v in bounds.GetMax()],
        "size_xyz_m": [v * units for v in bounds.GetSize()],
        "joints": joints,
        "rigid_bodies": bodies,
        "composition_errors": [str(e) for e in stage.GetCompositionErrors()],
        "verification": "OpenUSD structure only; no simulation or rendering performed",
    }


if __name__ == "__main__":
    report = {
        "inspected_utc": datetime.now(timezone.utc).isoformat(),
        "usd_version": list(Usd.GetVersion()),
        "measurement": "Authored world-aligned XYZ bounds times source metersPerUnit; not a physical measurement",
        "assets": [inspect(k, v) for k, v in ASSETS.items()],
    }
    output = HERE / "evidence/local_asset_inspection.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in report["assets"]:
        print(item["id"], [round(v, 4) for v in item["size_xyz_m"]],
              f'{len(item["joints"])} joints', f'{len(item["composition_errors"])} composition errors')
