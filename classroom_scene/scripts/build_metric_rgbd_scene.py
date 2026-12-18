"""Author the metric Z-up root and final manifest above the baked visual scene."""
from pathlib import Path
import json
from pxr import Usd,UsdGeom
ROOT=Path(__file__).resolve().parents[1]
scene=ROOT/'scenes/classroom_v5_rgbd.usda';config=ROOT/'config/rgbd_cases_v4.json'
if scene.exists() or config.exists():raise RuntimeError('Refuse to overwrite the registered metric scene or frozen cases')
s=Usd.Stage.CreateNew(str(scene));s.GetRootLayer().subLayerPaths=['classroom_v4_rgbd.usda'];UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,'Z');s.SetStartTimeCode(0);s.SetEndTimeCode(21600);s.SetTimeCodesPerSecond(120);s.SetDefaultPrim(s.GetPrimAtPath('/World'));s.GetRootLayer().Save()
m=json.loads((ROOT/'config/rgbd_cases_v3.json').read_text());m.update(scene=str(scene),revision='classroom-rgbd-v5-baked-metric',stage_units={'meters_per_unit':1.,'up_axis':'Z'});m['previous_recordings'].append('outputs/rgbd_testcases_20261029_v3');config.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
assert UsdGeom.GetStageMetersPerUnit(s)==1. and UsdGeom.GetStageUpAxis(s)=='Z' and not s.GetCompositionErrors()
print(scene)
