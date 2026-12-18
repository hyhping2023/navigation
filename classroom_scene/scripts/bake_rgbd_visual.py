"""Bake just the composed visual, eliminating SDK physics variant auto-switching."""
from pathlib import Path
import json,os
from pxr import Usd,Sdf,UsdGeom,UsdPhysics,UsdUtils
ROOT=Path(__file__).resolve().parents[1]
asset=ROOT/'assets/derived/L1Air_frozen_visual.usdc'
if asset.exists():raise RuntimeError('Refuse to overwrite frozen asset')
s=Usd.Stage.CreateInMemory();p=s.DefinePrim('/L1Visual','Xform');p.GetReferences().AddReference(str(ROOT.parent/'legacy_navigation/scenes/kitchen_l1_recording_demo.usda'),'/World/L1Air/DemoPhysics/Base/Visual');s.SetDefaultPrim(p)
p=s.GetPrimAtPath('/L1Visual/SDKModel');p.GetVariantSet('Physics').SetVariantSelection('none')
flat=s.Flatten();baked=Usd.Stage.Open(flat);audit=[];disable=[]
for p in list(baked.TraverseAll()):
 op=p.GetMetadata('apiSchemas');tokens=list(op.GetAppliedItems()) if op else []
 remove=[t for t in tokens if any(k in t for k in ['Physics','Physx','Newton','Isaac'])]
 if remove:p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([t for t in tokens if t not in remove]));audit.append({'path':str(p.GetPath()),'removed':remove})
 if p.GetName() in ['Physics','Joints'] or p.IsA(UsdPhysics.Joint):disable.append(str(p.GetPath()))
 assert not p.GetVariantSets().GetNames(),str(p.GetPath())
for path in sorted(disable,key=lambda x:x.count('/'),reverse=True):baked.GetPrimAtPath(path).SetActive(False)
UsdUtils.ModifyAssetPaths(flat,lambda p:os.path.relpath(p,asset.parent) if p and Path(p).is_absolute() and Path(p).exists() else p)
flat.Export(str(asset))
scene=ROOT/'scenes/classroom_v4_rgbd.usda'
s=Usd.Stage.CreateNew(str(scene));s.GetRootLayer().subLayerPaths=['classroom_v2_rgbd.usda'];s.SetDefaultPrim(s.GetPrimAtPath('/World'));s.SetStartTimeCode(0);s.SetEndTimeCode(21600);s.SetTimeCodesPerSecond(120)
s.GetPrimAtPath('/World/L1Air/DemoPhysics/Base/Visual').SetActive(False)
p=s.DefinePrim('/World/L1Air/DemoPhysics/Base/FrozenVisual','Xform');p.GetReferences().AddReference(os.path.relpath(asset,scene.parent))
s.GetRootLayer().Save()
m=json.loads((ROOT/'config/rgbd_cases_v1.json').read_text());m.update(revision='classroom-rgbd-v4-baked-visual',scene=str(scene),visual_path=str(p.GetPath()),previous_recordings=['outputs/rgbd_testcases_20261029_v1','outputs/rgbd_testcases_20261029_v2'],visual_physics_fix={'method':'Baked standalone composed USD visual, no variant sets or Isaac/Physics APIs; original SDK visual subtree inactive','asset':str(asset),'audit':audit})
(ROOT/'config/rgbd_cases_v3.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'scene':str(scene),'baked_bytes':asset.stat().st_size,'visual_prims_sanitized':len(audit)},ensure_ascii=False))
