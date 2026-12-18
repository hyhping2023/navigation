"""Check the originally blocked body region against the actual next C1 scan."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rgbnav.curvature_map import advance
from rgbnav.evaluation import read_json,write_json,sha256
from rgbnav.lidar_map import LidarMap
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_information import area
from rgbnav.ray_refinement import clip_polygon
from scripts.replay_ray_refinement import RayReplay


def analyze(folder):
    manifest=read_json(folder/'manifest.json');records=[];cfg=manifest['adapter_config']
    for number,case in enumerate(manifest['cases'],1):
        source=folder/'policy_outputs'/f'episode_{number:03d}_{case["task"]["target"]["name"]}'
        rows=[json.loads(x) for x in (source/'predictions.jsonl').read_text().splitlines()]
        replay=RayReplay(source,rows,cfg);seen=set()
        def restore(row):
            grid=LidarMap(cfg);file=source/f'frame_{row["frame"]:06d}.npz'
            with np.load(file) as data:
                for name in grid.FIELDS:setattr(grid,name,data[name].copy())
                grid.origin=data['origin'].copy();grid.time=row['time_s']
                grid.uncertainty_m=float(data['pose_uncertainty_m']);base=data['map_from_base'].copy()
                grid.ray_refinement=replay.context(row,data)
            return grid,np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])],file
        for index,row in enumerate(rows):
            active=row.get('controller_state',{}).get('adaptive_startup',{}).get('active_observation',{})
            decision=active.get('last_decision',{});key=decision.get('time_s')
            if (decision.get('policy')!='targeted_body_gap_joint_observation_and_motion'
                    or not decision.get('chosen') or key in seen):continue
            seen.add(key)
            following=next((x for x in rows[index+1:] if x['reason']=='startup_observation_new_scan_ready'),None)
            if following is None:continue
            original,pose,before_file=restore(row);current,_,after_file=restore(following)
            old_checker=StartupEgressChecker(original,[0.,0.]);new_checker=StartupEgressChecker(current,[0.,0.])
            endpoint=advance(pose,[decision['blocker_probe_distance_m'],0.],1.)
            before=bool(old_checker.known_body([endpoint]).all())
            after=bool(new_checker.known_body([endpoint]).all())
            context=current.ray_refinement;view=context.current;prior=context.prior()
            total=confirmed=body_or_ray_confirmed=0.
            for piece in decision['blocker_polygons']:
                weight=piece['area_m2'];total+=weight;polygon=np.asarray(piece['polygon'])
                if view is not None and prior is not None and view.polygon_free(polygon) and prior.polygon_free(polygon):
                    confirmed+=weight
                cell=current.cells(polygon.mean(0));index_cell=tuple(cell)
                if current.inside(cell) and new_checker.known[index_cell] and not new_checker.occupied[index_cell]:
                    body_or_ray_confirmed+=weight;continue
                if view is None:continue
                remaining=polygon;outside_pieces=[]
                a,b,c,d=cfg['robot']['footprint_xy_m']
                for normal,offset in (([1.,0.],a),([-1.,0.],-c),([0.,1.],b),([0.,-1.],-d)):
                    normal=view.rotation@normal;offset+=float(normal@view.pose[:2])
                    outside_pieces.append(clip_polygon(remaining,-normal,-offset))
                    remaining=clip_polygon(remaining,normal,offset)
                proof_area=area(remaining)
                for outside in outside_pieces:
                    if prior is not None and view.polygon_free(outside) and prior.polygon_free(outside):
                        proof_area+=area(outside)
                body_or_ray_confirmed+=min(weight,proof_area)
            records.append(dict(id=case['id'],decision_time_s=key,next_stopped_scan_time_s=following['time_s'],
                chosen=decision['chosen'],original_gap_area_m2=total,
                original_retreat_endpoint_body_known_before=before,
                original_retreat_endpoint_body_known_after=after,
                original_gap_current_and_independent_ray_free_fraction=confirmed/max(total,1e-12),
                original_gap_current_body_or_C1_proven_fraction=body_or_ray_confirmed/max(total,1e-12),
                source_npz_sha256=sha256(before_file),next_stopped_npz_sha256=sha256(after_file)))
    result=dict(scope='Read-only check of fixed original body polygons using actual next stopped C1 map and rays. '
        'No predicted visibility or world pose is substituted for evidence. An old endpoint becoming body-known '
        'does not certify a complete route or panorama from the new robot pose.',records=records,
        original_endpoint_body_certificates_gained=sum(not r['original_retreat_endpoint_body_known_before']
            and r['original_retreat_endpoint_body_known_after'] for r in records),
        original_gaps_partially_proven_after_scan=sum(r['original_gap_current_body_or_C1_proven_fraction']>.01 for r in records),
        original_gaps_fully_proven_after_scan=sum(r['original_gap_current_body_or_C1_proven_fraction']>.99 for r in records))
    write_json(folder/'actual_information_gain.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1]).resolve()),ensure_ascii=False))
