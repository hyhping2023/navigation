"""Audit prediction provenance/authority separately from navigation success."""
import argparse,hashlib,json,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True);a=parser.parse_args();p=a.round.resolve()
 e=read(p/'experiment.json');out=p/'localization_prediction_dataflow.json'
 if out.exists():raise FileExistsError(out)
 for name in e['cases']:
  while not (p/'native'/name/'result.json').exists():time.sleep(5)
 errors=[];records=[]
 for name in e['cases']:
  path=p/'native'/name/'decisions.jsonl';ds=[json.loads(l) for l in path.read_text().splitlines()];available=0;maxsource=-1;gaps=0
  for i,d in enumerate(ds):
   v=d.get('stage2_localization_view_prediction')
   if v is not None:
    available+=int(v['available']);last=v['last_source_sequence'];maxsource=max(maxsource,-1 if last is None else last)
    if last is not None and last>i:errors.append([name,i,'future_keyframe'])
    if v['map_revision']>d['map']['revision']:errors.append([name,i,'future_map'])
    if not v['prediction_only'] or not v['localization_acceptance_unchanged'] or v['free_space_authority']:errors.append([name,i,'prediction_authority'])
   if not d['tracking']['tracked'] and any(d['command_vw']):errors.append([name,i,'motion_without_actual_tracking'])
   gaps+=int(not d['tracking']['tracked'])
  records.append(dict(case=name,frames=len(ds),frames_with_available_prediction=available,
   latest_predictive_source_sequence=maxsource,actual_untracked_frames=gaps,outcome=read(p/'native'/name/'result.json')['outcome'],
   decision_sha256=sha(path)))
 old=ROOT/'depth_method/outputs/nav3d_v3_20261030_review_v6/frozen_source/depth_method'
 current=p/'frozen_source/depth_method';front={}
 for name in ['femto_dev/three_stage.py','femto_dev/navigation.py','rgbdnav/odometry.py']:
  front[name]=sha(current/name)==sha(old/name)
  if not front[name]:errors.append(['localization_frontend_changed',name])
 config=read(current/'config/femto_stage2_nav3d_v4.json');oldconfig=read(old/'config/femto_stage2_nav3d_v3.json')
 if config['slam']!=oldconfig['slam']:errors.append(['slam_acceptance_parameters_changed'])
 for key in ['prediction_writes_free_space','prediction_changes_localization_acceptance']:
  if config['localization_views'][key]:errors.append(['prediction_config_authority',key])
 snap=p/'final_analysis_source';snap.mkdir(exist_ok=True);source=Path(__file__);shutil.copy2(source,snap/source.name)
 result=dict(scope='localization_prediction_dataflow_and_authority_not_navigation_acceptance',passed=not errors,
  errors=errors,cases=records,localization_frontend_unchanged_from_v3=front,
  slam_acceptance_parameters_unchanged=config['slam']==oldconfig['slam'],
  prediction_is_not_localization_or_free_space_proof=True,new_native_executions=0,
  audit_source_sha256=sha(source))
 out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
 if errors:raise SystemExit(1)
if __name__=='__main__':main()
