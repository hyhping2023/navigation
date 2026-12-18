"""Freeze SDK visual API metadata so Isaac asset auto-configuration cannot add nested bodies."""
from pathlib import Path
import json
from pxr import Usd,UsdGeom,UsdPhysics,Sdf
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'scenes/classroom_v3_rgbd.usda'
if p.exists():raise RuntimeError('Revision already exists')
s=Usd.Stage.CreateNew(str(p));s.GetRootLayer().subLayerPaths=['classroom_v2_rgbd.usda'];s.SetStartTimeCode(0);s.SetEndTimeCode(21600);s.SetTimeCodesPerSecond(120);s.SetDefaultPrim(s.GetPrimAtPath('/World'))
visual=s.GetPrimAtPath('/World/L1Air/DemoPhysics/Base/Visual')
for _ in range(5):
 instances=[x for x in Usd.PrimRange(visual) if x.IsInstance()]
 if not instances:break
 for x in instances:x.SetInstanceable(False)
audit=[]
for x in list(Usd.PrimRange(visual)):
 op=x.GetMetadata('apiSchemas');tokens=list(op.GetAppliedItems()) if op else []
 remove=[t for t in tokens if any(k in t for k in ['Physics','Physx','Newton','Isaac'])]
 if remove:
  x.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([t for t in tokens if t not in remove]));audit.append({'path':str(x.GetPath()),'removed':remove})
 if x.IsA(UsdPhysics.Joint):x.SetActive(False)
s.GetRootLayer().Save()
m=json.loads((ROOT/'config/rgbd_cases_v1.json').read_text());m.update(revision='classroom-rgbd-v3-frozen-visuals',scene=str(p),previous_recording='outputs/rgbd_testcases_20261029_v1',visual_physics_fix={'method':'Remove all Isaac/Physics/Newton/Physx metadata APIs from visual subtree before asset auto-configuration; retain native chassis and wheel physics','removed_metadata':audit})
# Case poses, sampled goals, reference routes and scoring remain byte-equivalent JSON values.
old=json.loads((ROOT/'config/rgbd_cases_v1.json').read_text());assert m['cases']==old['cases'];assert m['protocol']==old['protocol']
(ROOT/'config/rgbd_cases_v2.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'scene':str(p),'visual_prims_sanitized':len(audit),'cases':len(m['cases'])}))
