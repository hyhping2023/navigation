"""Project rejecting depth returns onto calibrated robot bounds after the run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'src'))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.v17_pixel_volume import transform


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    run=a.run_dir.resolve();output=run/'self_occlusion_diagnosis.json'
    if output.exists():raise RuntimeError('Do not overwrite diagnosis')
    diagnosis=json.loads((run/'missing_pixel_diagnosis.json').read_text())
    runtime=json.loads((run/'native_attempt3/runtime.json').read_text())
    ed=optical_to_base(runtime['camera_opengl_to_base_row_matrices']['depth'])
    captures={x['depth_frame'][0]:x for x in runtime['captures']};rows=[]
    for source in diagnosis['rows']:
        data=np.load(run/f"native_attempt3/rgbd_{captures[source['source_frame']]['step']:05d}.npz");k=data['depth_K']
        for sample in source['necessary_corner_and_center_samples']:
            if sample['necessary_sample_clear'] or not sample['depth_valid']:continue
            x,y=sample['pixel'];z=sample['raw_depth_m']
            point=transform(np.array([[(x+.5-k[0,2])*z/k[0,0],(y+.5-k[1,2])*z/k[1,1],z]]),ed)[0]
            exact=[];tolerated=[]
            for body in runtime['collision_bounds_from_current_usd']:
                lo,hi=np.asarray(body['bounds_base_m'])
                if ((point>=lo)&(point<=hi)).all():exact.append(body['prim'])
                if ((point>=lo-.005)&(point<=hi+.005)).all():tolerated.append(body['prim'])
            rows.append({'source_frame':source['source_frame'],'pixel':sample['pixel'],
                'measured_depth_m':z,'query_optical_z_m':sample['optical_query_z_m'],'measured_return_base_m':point.tolist(),
                'inside_robot_collision_AABB':exact,'inside_AABB_with_5mm_tolerance':tolerated})
    result={'scope':'post-run projection with calibrated robot bounds, no environment ground truth',
        'time_eligible_frames':diagnosis['time_eligible_frames'],'frames_failing_necessary_samples':diagnosis['frames_failing_necessary_samples'],
        'rejecting_valid_samples':len(rows),'samples_inside_robot_AABB':sum(bool(x['inside_robot_collision_AABB']) for x in rows),
        'rows':rows,'interpretation':'Closer valid returns prevent free-space evidence. Their locations inside robot AABBs support self-occlusion, but do not prove exact mesh surface identity. Masking them must retain unknown space, not create free space.',
        'physics_steps':0,'model_calls':0,'actions':0,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'earlier_name_display_correction':'near_return_diagnosis.json used a wrong dictionary key for the body label (displayed null). Geometry and counts are unchanged; this version uses the recorded prim key and reports exact containment separately.'}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
