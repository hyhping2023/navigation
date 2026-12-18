"""Independently inspect current faucet RGB/depth association rejection causes."""
from pathlib import Path
from collections import Counter
import json,sys,numpy as np
O=Path(__file__).resolve().parents[1];C=O/'runs/kitchen20_12';sys.path[:0]=[str(C/'source_snapshot/depth_method'),str(C/'source_snapshot/our_method')]
from rgbd_v4.faucet_track import FaucetRegionTrack
from rgbd_v4.target import world_points
from workarea_provenance import WorkareaAudit
rows=list(map(json.loads,(C/'decisions.jsonl').open()));audit=WorkareaAudit(rows,C);counts=Counter();samples=[]
for r in rows:
 if r['goal_category']!='sink':continue
 seq=r['observation_sequence'];p=C/'inference'/f'{seq:06d}.response.npz'
 if not p.exists():continue
 cal=audit.faucet.calibrations.get(r['leg'])
 if cal is None or seq<cal['sequence']:continue
 g=audit.graph(seq);frame=audit.frame(seq);pose=np.array(r['estimated_pose_se2']);t=FaucetRegionTrack(audit.config,'sink',audit.adapter,g)
 with np.load(p) as d:t.identity_landmarks=(seq,frame.time_s,[dict(mask=m.copy(),score=float(s),label='faucet') for m,s in zip(d['identity_landmark_masks'],d['identity_landmark_scores'])])
 items=t._measure_faucets(frame,pose);corrected=g.source_pose(cal['anchor'],np.array(cal['pose']));expected=world_points(np.array(cal['faucet_point'])[None,:],corrected)[0]
 candidates=[];matches=[]
 for i in items:
  xy=None if i['world'] is None else float(np.linalg.norm(i['world'][:2]-expected[:2]));z=None if i['world'] is None else float(i['world'][2]-expected[2])
  ok=xy is not None and xy<=t.p['instance_association_radius_m'] and abs(z)<=t.op['region_update_limit_m']
  candidates.append(dict(score=i['score'],depth_points=i['points'],raw_bounds=i['bounds']['bounds'],complete=i['bounds']['complete_view'],xy_error_m=xy,height_delta_m=z,world=None if i['world'] is None else i['world'].tolist(),matches=ok))
  if ok:matches.append(i)
 if not items:reason='no_RGB_faucet'
 elif not any(i['world'] is not None for i in items):reason='insufficient_current_depth'
 elif len(matches)>1:reason='ambiguous_metric_faucet'
 elif len(matches)==1:reason='associated_complete' if matches[0]['bounds']['complete_view'] else 'associated_cropped'
 elif any(c['xy_error_m'] is not None and c['xy_error_m']<=t.p['instance_association_radius_m'] for c in candidates):reason='height_gate_rejects_metric_faucet'
 else:reason='XY_instance_gate_rejects_metric_faucet'
 if seq>=980:counts[reason]+=1
 samples.append(dict(sequence=seq,time_s=r['observation_time_s'],reason=reason,candidates=candidates,expected_world=expected.tolist(),status=r['status']))
d=dict(passed=True,scope='Actual archived faucet masks and calibrated current depth, estimated pose only; diagnosis does not modify policy.',near_field_reason_counts=dict(counts),samples=samples,
 existing_height_gate_m=t.op['region_update_limit_m'] if samples else None,existing_XY_association_m=t.p['instance_association_radius_m'] if samples else None)
(O/'faucet_measurement_analysis.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(passed=True,near_field_reason_counts=dict(counts))))
