"""Reproduce circle clearance from archived maps without rerunning navigation."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
sys.path.insert(0,str(CASE/'source_snapshot/depth_method'))
from rgbd_v3.geometry import CircleMap

def main():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));samples=[]
    for seq in [1060,1065,1180]:
        path=CASE/'maps'/f'{seq:06d}.npz'
        with np.load(path) as a:
            c=CircleMap(a['single_free'],a['single_occupied'],a['origin'],float(a['resolution']),
                        float(a['v3_circle_radius_m']),prior=(a['prior_anchor'],.5))
            pose=a['pose'];ids=np.argwhere(c.blocked);lower=c.origin+ids*c.resolution
            offset=np.maximum(np.maximum(lower-pose[:2],pose[:2]-(lower+c.resolution)),0.)
            distance=np.linalg.norm(offset,axis=1);inside=distance<=c.radius+1e-12;blocked=ids[inside]
            cells=[dict(index=q.tolist(),lower_xy=(c.origin+q*c.resolution).tolist(),
                        distance_to_closed_cell_m=float(d),circle_overlap_m=float(c.radius-d),
                        occupied=bool(a['single_occupied'][tuple(q)]),
                        unknown=bool(a['single_unknown'][tuple(q)])) for q,d in zip(blocked,distance[inside])]
            samples.append(dict(sequence=seq,time_s=float(a['time_s']),recorded_status=rows[seq]['status'],
                exact_circle_clear=bool(c.clear(pose)),circle_radius_m=c.radius,
                blocked_cells_in_circle=cells,map_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert samples[0]['exact_circle_clear'] and all(not s['exact_circle_clear'] for s in samples[1:])
    assert all(len(s['blocked_cells_in_circle'])==1 and s['blocked_cells_in_circle'][0]['occupied']
               and not s['blocked_cells_in_circle'][0]['unknown'] for s in samples[1:])
    r=rows[-1];source_score=json.loads((CASE/'operable_geometry_eval_only.json').read_text())['source_scores'][0]
    result=dict(passed=True,scope='Exact original CircleMap.clear replay on three archived map snapshots; no new motion or model calls.',
        navigation_runs=0,model_calls=0,future_frames_used=False,GT_used_for_motion=False,
        final_status=r['status'],first_current_circle_stop_s=next(q['observation_time_s'] for q in rows if q['status']=='v4_current_circle_observation_required'),
        samples=samples,last_recovery=r['v4']['recovery'],stage2_reverse_nonzero_frames=sum(q['stage']==2 and q['command_vw'][0]<0 for q in rows),
        source_board_controller_arrival_s=79.2,source_board_independent_front_yaw_error_rad=source_score['independent_front_yaw_error_rad'],
        source_board_independent_front_aligned=source_score['front_aligned'],
        interpretation='The recorded outer-circle gate becomes blocked by one occupied grid cell, not an unknown cell. This does not establish physical body contact or prove a changed recovery would succeed.')
    (OUT/'near_field_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','last_recovery')},ensure_ascii=False))

if __name__=='__main__':main()
