"""Inspect actual saved near-field maps and local geometry; no changed trajectory."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[1];CASE=OUT/'runs/kitchen20_12'
sys.path.insert(0,str(CASE/'source_snapshot/depth_method'))
from rgbd_v3.geometry import CircleMap

def main():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));samples=[]
    available=sorted(int(p.stem) for p in (CASE/'maps').glob('*.npz'))
    interesting={rows[-1]['observation_sequence']};seen=set()
    for r in rows:
        if r['stage']==3 or any(k in r['status'] for k in ('body_recovery','blocked','motion_unavailable','arrived','wait_for_associated_front','circle_observation_required','no_reachable_facing_region')):
            key=(r['leg'],r['status'])
            if key not in seen:interesting.add(r['observation_sequence']);seen.add(key)
        if any(e['event']=='finished' and e['action']=='body_recovery' and abs(e['time_s']-r['observation_time_s'])<1e-7 for e in r['v4']['recovery']['events']):interesting.add(r['observation_sequence'])
    selected=sorted({max((s for s in available if s<=seq),default=available[0]) for seq in interesting})
    for seq in selected:
        path=CASE/'maps'/f'{seq:06d}.npz'
        with np.load(path) as a:
            c=CircleMap(a['single_free'],a['single_occupied'],a['origin'],float(a['resolution']),
                        float(a['v3_circle_radius_m']),prior=(a['prior_anchor'],.5))
            pose=a['pose'];ids=np.argwhere(c.blocked);lower=c.origin+ids*c.resolution
            offset=np.maximum(np.maximum(lower-pose[:2],pose[:2]-(lower+c.resolution)),0.)
            distance=np.linalg.norm(offset,axis=1);inside=distance<=c.radius+1e-12;blocked=ids[inside]
            cells=[dict(index=q.tolist(),lower_xy=(c.origin+q*c.resolution).tolist(),
                        distance_to_closed_cell_m=float(d),circle_overlap_m=float(c.radius-d),
                        occupied=bool(a['single_occupied'][tuple(q)]),unknown=bool(a['single_unknown'][tuple(q)]))
                   for q,d in zip(blocked,distance[inside])]
            samples.append(dict(sequence=seq,time_s=float(a['time_s']),recorded_status=rows[seq]['status'],
                exact_planning_circle_clear=bool(c.clear(pose)),circle_radius_m=c.radius,
                blocked_cells_in_circle=cells,map_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    geometry=json.loads((CASE/'operable_geometry_eval_only.json').read_text());r=rows[-1]
    arrivals=[dict(sequence=q['observation_sequence'],time_s=q['observation_time_s'],leg=q['leg'],category=q['goal_category'],
        local_surface_edge=q['v4']['local_surface_edge'],workarea_edge=q['v4']['workarea_edge']) for q in rows if q['status']=='arrived_rgbd_confirmed' and q['terminal']]
    result=dict(passed=all(abs(s['time_s']-rows[s['sequence']]['observation_time_s'])<1e-7 for s in samples),
        scope='Exact CircleMap on causal saved snapshots, actual local-front evidence and separate posthoc scores.',
        navigation_runs=0,model_calls=0,future_frames_used=False,GT_used_for_motion=False,
        final_status=r['status'],samples=samples,last_recovery=r['v4']['recovery'],
        final_local_surface_edge=r['v4']['local_surface_edge'],final_workarea_edge=r['v4']['workarea_edge'],
        controller_arrivals=arrivals,posthoc_geometry=geometry,
        stage2_reverse_nonzero_frames=sum(q['stage']==2 and q['command_vw'][0]<0 for q in rows),
        interpretation='v23 circle clearance is for route/staging selection and recovery endpoints. Actual requests use the padded full-body continuous certificate and every early brake, audited separately. Map overlap is not physical contact.')
    (OUT/'near_field_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],snapshots=len(samples),arrivals=len(arrivals),final_status=r['status'])))
if __name__=='__main__':main()
