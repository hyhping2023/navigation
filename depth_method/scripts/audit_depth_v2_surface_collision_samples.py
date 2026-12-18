"""Review old collision RGB-D samples, without claiming collision prevention."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(ROOT/'depth_method/scripts')]
from rgbd_v2.plane_navigation import TwoPlaneMap
from experiment_depth_v2_surface_slices import filtered_depth


def main():
    root=ROOT/'depth_method/outputs/depth_v2_surface_slices_20261103_v1'
    output=root/'old_collision_source_review.json'
    if output.exists():raise FileExistsError(output)
    previous=ROOT/'depth_method/outputs/depth_v2_optimization_20261103_v1/old_collision_pose_review_eval_only.json'
    settings=json.loads((ROOT/'depth_method/config/femto_depth_v2_surface_contours_v1.json').read_text())['depth_v2']['two_plane']['surface_slices']
    results=[]
    for case in json.loads(previous.read_text())['cases']:
        folder=ROOT/case['folder'];c=json.loads((folder/'derived_config.json').read_text());new=deepcopy(c)
        new['development']['stage2_navigation']['depth_v2']['two_plane']['surface_slices']=settings
        rows=[json.loads(line) for line in (folder/'decisions.jsonl').open()]
        rows=[r for r in rows if r['tracking']['tracked'] and r['observation_time_s']<case['collision_s']]
        samples=[]
        for lag in [3.,2.,1.,0.]:
            target=rows[-1]['observation_time_s']-lag
            r=min(rows,key=lambda row:abs(row['observation_time_s']-target));seq=r['observation_sequence']
            path=folder/'depth_f32'/f'{seq:06d}.npy';depth=filtered_depth(path,c)
            frame=SimpleNamespace(depth_m=depth,time_s=r['observation_time_s'],sequence=seq)
            old=TwoPlaneMap(c);candidate=TwoPlaneMap(new)
            for g in (old,candidate):g.integrate(frame,np.asarray(r['estimated_pose_se2']))
            assert np.all(candidate.occupied[old.occupied])
            assert np.array_equal(candidate.free_at,old.free_at)
            extra=candidate.occupied&~old.occupied
            samples.append(dict(sequence=seq,time_s=r['observation_time_s'],depth_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                recorded_pose=r['estimated_pose_se2'],original_hits_retained=True,free_ray_evidence_equal=True,
                old_occupied=[int(old.occupied[:,:,k].sum()) for k in range(2)],
                added_occupied=[int(extra[:,:,k].sum()) for k in range(2)],
                old_green_to_occupied=[int((extra&old.free_voxels())[:,:,k].sum()) for k in range(2)]))
        results.append(dict(case=case['case'],folder=case['folder'],samples=samples))
        print(json.dumps(dict(case=case['case'],samples=len(samples))),flush=True)
    record=dict(scope='old_collision_single_frame_geometry_review_not_reexecution_or_prevention_evidence',
        new_native_executions=0,old_scores_changed=False,cases=results,passed=True,
        previous_selection_sha256=hashlib.sha256(previous.read_bytes()).hexdigest())
    output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
