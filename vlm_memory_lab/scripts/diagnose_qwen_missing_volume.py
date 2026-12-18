"""Explain the first unproved prism using saved measured poses and camera optics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'src'))
from vlm_memory_lab.geometry.free_volume import box_vertices,local_from_base
from vlm_memory_lab.geometry.v17_pixel_volume import transform
from vlm_memory_lab.estimation.depth_motion import optical_to_base


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output-name',default='missing_volume_diagnosis.json');args=p.parse_args()
    run=args.run_dir.resolve();output=run/args.output_name
    if Path(args.output_name).name!=args.output_name:raise ValueError('Output must be a basename')
    if output.exists():raise RuntimeError('Do not overwrite diagnosis')
    native=run/'native_attempt3';runtime=json.loads((native/'runtime.json').read_text())
    replay=json.loads((run/'space_replay/space_evidence.json').read_text());last=replay['rows'][-1]
    missing=last['assessments']['forward']['volume_proof']['first_unproved_volume_m'];vertices=box_vertices(missing['low'],missing['high'])
    now=last['time_s'];horizon=last['assessments']['forward']['required_evidence_horizon_s'];origin=np.asarray(last['pose'][:2])
    events=json.loads((native/'sensor_context_events.json').read_text());history=[x for x in events if x['frame_id']<=last['frame_id']][-32:]
    capture={x['depth_frame'][0]:x for x in runtime['captures']};ed=optical_to_base(runtime['camera_opengl_to_base_row_matrices']['depth'])
    rows=[]
    for event in history:
        if now+horizon-event['time_s']>3.+1e-8:continue
        data=np.load(native/f"rgbd_{capture[event['frame_id']]['step']:05d}.npz");k=data['depth_K'];z=data['depth_optical_z_m'];height,width=z.shape
        camera_from_local=np.linalg.inv(local_from_base(event['pose'])@ed)
        source_radius=np.linalg.norm(vertices[:,:2]-np.asarray(event['pose'][:2]),axis=1).max()
        query_radius=np.linalg.norm(vertices[:,:2]-origin,axis=1).max()
        padding=.01+.01+source_radius*.01+query_radius*.01+(now+horizon-event['time_s'])*.002
        expanded=box_vertices(vertices.min(0)-[padding,padding,0],vertices.max(0)+[padding,padding,0])
        def projected(points):
            optical=transform(points,camera_from_local);uv=optical[:,:2]/optical[:,2,None]*np.diag(k)[:2]+k[:2,2]-.5
            return {'optical_z_min_max_m':[float(optical[:,2].min()),float(optical[:,2].max())],
                'uv_min':uv.min(0).tolist(),'uv_max':uv.max(0).tolist(),
                'within_nominal_fov':bool((uv.min(0)>=0).all() and (uv.max(0)<=[width-1,height-1]).all()),
                'within_valid_depth_range':bool(optical[:,2].min()>=.25 and optical[:,2].max()<=2.88)}
        bare,full=projected(vertices),projected(expanded)
        rejection='outside_FOV' if not full['within_nominal_fov'] else ('outside_depth_range' if not full['within_valid_depth_range'] else 'requires_pixel_depth_proof')
        optical=transform(expanded,camera_from_local);sampled=np.vstack((optical,optical.mean(0)))
        uv=sampled[:,:2]/sampled[:,2,None]*np.diag(k)[:2]+k[:2,2]-.5;indices=np.rint(uv).astype(int)
        pixel_details=[]
        for xy,point in zip(indices,sampled):
            if not (0<=xy[0]<width and 0<=xy[1]<height):continue
            measured=float(z[xy[1],xy[0]])
            valid=bool(np.isfinite(measured) and .25<=measured<=2.88)
            clears=bool(valid and measured-.005-.001*measured**2>=point[2]-1e-8)
            pixel_details.append({'pixel':xy.tolist(),'optical_query_z_m':float(point[2]),
                'raw_depth_m':measured if np.isfinite(measured) else None,'depth_valid':valid,'necessary_sample_clear':clears})
        rows.append({'source_frame':event['frame_id'],'source_time_s':event['time_s'],'relative_uncertainty_padding_m':float(padding),
            'unpadded':bare,'padded':full,'early_rejection':rejection,'necessary_corner_and_center_samples':pixel_details,
            'all_necessary_samples_clear':len(pixel_details)==9 and all(x['necessary_sample_clear'] for x in pixel_details)})
    counts={k:sum(x['early_rejection']==k for x in rows) for k in ['outside_FOV','outside_depth_range','requires_pixel_depth_proof']}
    result={'scope':'post-run optics/uncertainty diagnosis of first unproved leaf only; not a changed safety predicate or sole root-cause claim',
        'first_unproved_volume':missing,'query_time_s':now,'complete_stop_horizon_s':horizon,'source_frames_in_archive':len(history),
        'time_eligible_frames':len(rows),'classification':counts,'source_query_position_budget_each_m':.01,'source_query_yaw_budget_each_rad':.01,
        'frames_failing_necessary_samples':sum(not x['all_necessary_samples_clear'] for x in rows),
        'depth_camera_optical_to_base':ed.tolist(),'rows':rows,'physics_steps':0,'actions':0,'model_calls':0,'training_runs':0,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'eligible_frames':len(rows),'classification':counts,'last_frame':rows[-1]},indent=2))


if __name__=='__main__':main()
