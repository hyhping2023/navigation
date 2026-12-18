"""Use a causally earlier archived map; execute no future navigation motion."""
from pathlib import Path
from types import SimpleNamespace
import copy, hashlib, json, sys
import numpy as np

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v16/source'
sys.path[:0]=[str(C/'depth_method'),str(C/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.operable import OperablePolicy
from rgbd_v3.geometry import CircleMap

old=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v13_repeat_01/runs/kitchen20_12/native/kitchen20_12'
rows={r['observation_sequence']:r for r in map(json.loads,(old/'decisions.jsonl').read_text().splitlines())}
bad=next(r for r in rows.values() if r['v4'].get('view_correction') and
    r['v4'].get('staging_region') and np.linalg.norm(np.array(r['v4']['view_correction']['point'])-
    r['v4']['staging_region']['center'])>.02)
before=rows[bad['observation_sequence']-1]
view=copy.deepcopy(before['v4']['view_correction'])
snapshot=old/'maps'/f"{before['observation_sequence']//5*5:06d}.npz"
with np.load(snapshot,allow_pickle=False) as z:
    assert float(z['time_s'])<=before['observation_time_s']
    circle=CircleMap(z['single_free']|z['single_occupied'],z['single_occupied'],
        z['origin'],float(z['resolution']),float(z['v3_circle_radius_m']))
    map_time=float(z['time_s'])
config=load_nav3d(C/'depth_method/config/femto_depth_v4_target_centered_v16.json')
p=OperablePolicy(config,'sink')
p.edge.current=lambda:before['v4']['workarea_edge']
p.view_correction=copy.deepcopy(view)
p.view_correction_origin=np.array(rows[round(view['started_s']*10)]['estimated_pose_se2'])[:2]
p.staging_gap_floor=.4
p._planning_circle=lambda:circle
pose=np.array(before['estimated_pose_se2'])
passed=p._widen_pending_view(SimpleNamespace(time_s=before['observation_time_s']),pose)
normal=np.array(before['v4']['workarea_edge']['normal'])
tangent=np.array(before['v4']['workarea_edge']['tangent'])
actual=p.view_correction['point']
result=dict(scope='recorded_pending_view_planning_component_no_future_motion',
    passed=bool(passed),original_decision_sequence=bad['observation_sequence'],
    original_decision_time_s=bad['observation_time_s'],map_snapshot_time_s=map_time,
    map_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    old_pending_view_point=view['point'],old_replanned_destination=bad['v4']['staging_region']['center'],
    new_observation_point=actual,
    tangent_change_m=float((np.array(actual)-view['point'])@tangent),
    outward_change_m=float((np.array(actual)-view['point'])@normal),
    semantic_time_preserved=p.view_correction['source_time_s']==view['source_time_s'],
    circle_route_in_saved_map=bool(passed),native_future_brakes_executed=False,
    new_navigation_runs=0,new_model_calls=0,GT_input=False)
p.shutdown()
(OUT/'archived_pending_view_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
