"""Run with usd-core or Isaac's Python to audit the camera-only scene composition."""
import argparse
import hashlib
import json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); a = p.parse_args()
scene = ROOT/'scenes/classroom_depth_v1.usda'; stage = Usd.Stage.Open(str(scene))
bad = []; cameras = []; arms = []; types = {}
for prim in stage.Traverse():
    name = prim.GetName().lower(); kind = prim.GetTypeName(); schemas = list(prim.GetAppliedSchemas())
    types[kind] = types.get(kind, 0) + 1
    if ('lidar' in name or 'laser' in name or name in ['c1', 'c1_lidar'] or
            'lidar' in kind.lower() or any('lidar' in s.lower() for s in schemas)):
        bad.append(str(prim.GetPath()))
    if prim.IsA(UsdGeom.Camera): cameras.append(str(prim.GetPath()))
    if name in ['xarm_left_link7', 'xarm_right_link7']: arms.append(str(prim.GetPath()))
camera = '/World/L1Air/DemoPhysics/Base/NavigationRGBD'
assert stage.GetCompositionErrors() == []
assert UsdGeom.GetStageMetersPerUnit(stage) == 1. and str(UsdGeom.GetStageUpAxis(stage)) == 'Z'
assert not bad and camera in cameras and len(arms) == 2
result = dict(passed=True, scene=str(scene.relative_to(ROOT.parent)), active_lidar_prims=bad,
    cameras=cameras, navigation_camera=camera, retained_arm_ends=arms,
    meters_per_unit=1., up_axis='Z', scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
    scope='USD composition only; no native simulation or navigation execution', prim_type_counts=types)
a.output.parent.mkdir(parents=True, exist_ok=True)
if a.output.exists(): raise FileExistsError(a.output)
a.output.write_text(json.dumps(result, indent=2)+'\n'); print(json.dumps(result, indent=2))
