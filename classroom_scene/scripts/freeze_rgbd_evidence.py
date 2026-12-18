"""Freeze runnable layered scene and metadata without duplicating existing source assets."""
from pathlib import Path
import argparse,hashlib,json,math,os,shutil
from pxr import Gf,Sdf,Usd,UsdGeom,UsdUtils
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
m=json.loads((out/'door/manifest.json').read_text());layers=out/'scene_layers';layers.mkdir(exist_ok=False)
names=['classroom_v1.usda','classroom_v2_rgbd.usda','classroom_v4_rgbd.usda','classroom_v5_rgbd.usda']
for name in names:
 source=ROOT/'scenes'/name;clone=Sdf.Layer.CreateAnonymous();clone.TransferContent(Sdf.Layer.FindOrOpen(str(source)))
 def resolve(path):
  if path in names:return path
  candidate=(source.parent/path).resolve()
  return os.path.relpath(candidate,layers) if candidate.exists() else path
 UsdUtils.ModifyAssetPaths(clone,resolve);clone.Export(str(layers/name))
scene=Usd.Stage.CreateNew(str(out/'classroom_snapshot.usda'));scene.GetRootLayer().subLayerPaths=['scene_layers/classroom_v5_rgbd.usda'];scene.SetDefaultPrim(scene.GetPrimAtPath('/World'));UsdGeom.SetStageMetersPerUnit(scene,1.);UsdGeom.SetStageUpAxis(scene,'Z');scene.SetStartTimeCode(0);scene.SetEndTimeCode(21600);scene.SetTimeCodesPerSecond(120);scene.GetRootLayer().Save()
assert not scene.GetCompositionErrors()
assert UsdGeom.GetStageMetersPerUnit(scene)==1 and UsdGeom.GetStageUpAxis(scene)=='Z'
assets=out/'source_snapshot';assets.mkdir(exist_ok=False)
for src in (ROOT/'scripts').glob('*.py'):shutil.copy2(src,assets/src.name)
shutil.copy2(ROOT/'config/rgbd_cases_v4.json',out/'frozen_cases.json')
fx=640/(2*math.tan(math.radians(43.5)))
calibration={'image_size_wh':[640,480],'K':[[fx,0,320],[0,fx,240],[0,0,1]],'K_convention':'Continuous image coordinates with principal point at image centre; integer sample centres offset by .5','distortion':[],'model':'Ideal pinhole, RGB and optical-axis depth on identical pixel grid','camera_path':m['camera_path'],'mount_position_base_m':[.13,0,.98],'robot_forward':'+X','camera_forward':'USD -Z, +X of robot with 15 degree downward pitch','horizontal_fov_deg':87,'depth_unit_png_m':.001,'depth_annotator':'distance_to_image_plane','valid_depth_m':[.2,8],'invalid_depth':0,'hardware_calibrated':False}
(out/'camera_calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
episode=out/'door/episodes/door_01';obs=json.loads((episode/'observations.jsonl').read_text().splitlines()[0]);depth=np.asarray(Image.open(episode/obs['depth_mm']))
cam=UsdGeom.Camera(scene.GetPrimAtPath(m['camera_path']));cm=UsdGeom.Xformable(cam).GetLocalTransformation();q=obs['quaternion_wxyz']
body=Gf.Matrix4d().SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));body.SetTranslateOnly(Gf.Vec3d(*obs['position']));world=cm*body;origin=world.ExtractTranslation()
probes=[]
for u,v in [(320,400),(320,440),(260,440),(380,440)]:
 ray=world.TransformDir(Gf.Vec3d((u+.5-320)/fx,-(v+.5-240)/fx,-1));expected=-origin[2]/ray[2];actual=float(depth[v,u])/1000
 probes.append({'pixel_uv':[u,v],'expected_floor_optical_z_m':expected,'actual_depth_m':actual,'error_m':actual-expected})
assert max(abs(r['error_m']) for r in probes)<.002
(out/'depth_metric_probe.json').write_text(json.dumps({'case':'door_01','frame':0,'method':'Z=0 floor, measured native pose, USD camera extrinsic, optical-axis depth at pixel centre','probes':probes,'max_error_m':max(abs(r['error_m']) for r in probes)},indent=2)+'\n')
checks=[]
for shard in sorted(p for p in out.iterdir() if (p/'launch.json').exists()):
 visual=json.loads((shard/'visual_physics_check.json').read_text());units=json.loads((shard/'stage_units_check.json').read_text());dofs=json.loads((shard/'robot_dofs.json').read_text());cert=json.loads((shard/'native_geometry_certification.json').read_text())
 assert not visual['unexpected_physics_paths'] and len(dofs)==2 and units=={'meters_per_unit':1.0,'up_axis':'Z'} and not any(c['failures'] for c in cert)
 logs=(shard/'isaac.log').read_text(errors='replace');errors=[x for x in logs.splitlines() if '[Error]' in x and any(k in x for k in ['physx','physicsschema'])]
 assert not errors,errors
 checks.append({'shard':shard.name,'gpu':json.loads((shard/'launch.json').read_text())['gpu'],'visual_physics':visual,'stage_units':units,'wheel_dofs':dofs,'certified_cases':len(cert),'physx_errors':errors})
(out/'recording_validation.json').write_text(json.dumps({'status':'passed','scene_composition_errors':[],'units':'metres / Z up','depth_metric_probe_passed':True,'native_checks':checks,'prior_runs':['../rgbd_testcases_20261029_v1/recording_audit.json','../rgbd_testcases_20261029_v2/recording_audit.json','../rgbd_testcases_20261029_v3/recording_audit.json']},indent=2)+'\n')
print(json.dumps({'snapshot':str(out/'classroom_snapshot.usda'),'validated_shards':len(checks),'native_cases':sum(c['certified_cases'] for c in checks)}))
