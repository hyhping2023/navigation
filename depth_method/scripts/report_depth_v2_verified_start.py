"""Standalone report of independent fixed-start RGB-D development trials."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
from datetime import datetime,timezone
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(Path(__file__).parent)]
from report_depth_v2 import video
from report_depth_v2_slice_navigation import layered_maps,current_cloud
from rgbdnav.contracts import pose_matrix,base_from_optical,transform


def read(p):return json.loads(p.read_text())
def write(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def display_slices_without_map_cache(cloud,config,row):
    """Display-only measured points; never fabricate a fused/free-map export."""
    points=np.asarray(cloud['points']).reshape(-1,3);pose=np.asarray(row['estimated_pose_se2']);layers=[]
    for i,box in enumerate(config['robot']['collision_boxes_base']):
        low=box['center'][2]-box['size'][2]/2;high=box['center'][2]+box['size'][2]/2
        selected=points[(points[:,2]>=low)&(points[:,2]<=high)]
        image=Image.new('RGB',(600,600),(145,151,158));draw=ImageDraw.Draw(image)
        def xy(v):return ((v[0]-pose[0]+2)*150,(2-v[1]+pose[1])*150)
        for point in selected:
            x,y=xy(point)
            if 0<=x<600 and 0<=y<600:draw.ellipse((x-1,y-1,x+1,y+1),fill=(211,72,66))
        half=np.asarray(box['size'][:2])/2+.04
        c,s=np.cos(pose[2]),np.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
        corners=(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half+box['center'][:2])@rot.T+pose[:2]
        outline=[xy(v) for v in corners];draw.line(outline+[outline[0]],fill='white',width=3)
        buffer=io.BytesIO();image.save(buffer,format='PNG')
        layers.append(dict(name=('底座层' if i==0 else '上身层')+'（末帧显示切片）',height=[low,high],
            image='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode(),
            display_only=True,source_sequence=cloud['sequence'],display_points=len(selected),free_evidence_created=False))
    return layers,dict(sequence=cloud['sequence'],time_s=row['observation_time_s'],pose=pose.tolist(),
                       current_frame_display_only=True,fused_map_cache_available=False)


def attach_floor_error_display(cloud,config):
    points=np.asarray(cloud['points'],float).reshape(-1,3)
    matrix=pose_matrix(cloud['source_pose'])@base_from_optical(config['camera']);origin=matrix[:3,3]
    optical=transform(points,np.linalg.inv(matrix));z=optical[:,2]
    error=config['mapping']['depth_error_constant_m']+config['mapping']['depth_error_quadratic_m']*z*z
    vector=(points-origin)*np.divide(error,z,out=np.zeros_like(z),where=z>0)[:,None]
    selected=np.flatnonzero((points[:,2]<.02)&(points[:,2]+abs(vector[:,2])>=.02))
    if len(selected)>1024:selected=selected[np.linspace(0,len(selected)-1,1024).astype(int)]
    cloud.update(floor_error_segments=np.stack((points[selected]-vector[selected],points[selected]+vector[selected]),axis=1).tolist(),
                 error_segments_are_not_measured_obstacle_points=True,
                 depth_error_constant_m=config['mapping']['depth_error_constant_m'],
                 depth_error_quadratic_m=config['mapping']['depth_error_quadratic_m'])


def case_summary(folder):
    result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
    rows=[]
    with (folder/'decisions.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            item={k:row[k] for k in ['stage','status','observation_sequence','observation_time_s',
                'estimated_pose_se2','command_vw','computation_timings_s','prior_anchor_se2'] if k in row}
            item['depth_v2']={key:row.get('depth_v2',{}).get(key)
                              for key in ['departure_baseline','directional_evidence_hold','packet_goal_assessment']}
            rows.append(item)
    transitions=[];last=None
    for row in rows:
        if row['stage']!=last:
            transitions.append(dict(stage=row['stage'],time_s=row['observation_time_s'],status=row['status']));last=row['stage']
    runtime={}
    for key in ['mapping_s','localization_s','planning_and_control_s','final_lease_check_s','total_s']:
        a=np.array([r.get('computation_timings_s',{}).get(key,np.nan) for r in rows]);a=a[np.isfinite(a)]
        if len(a):runtime[key]=dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max()))
    startup_drift=None;localization=None
    if (folder/'states_eval_only.npy').exists():
        states=np.load(folder/'states_eval_only.npy',allow_pickle=False)
        handover=next((r['observation_time_s'] for r in rows if r['stage']>=2),rows[-1]['observation_time_s'])
        selected=states[states[:,0]<=handover+1e-9]
        if len(selected):startup_drift=float(np.linalg.norm(selected[:,1:3]-states[0,1:3],axis=1).max())
        if len(states):
            c,s=np.cos(states[0,4]),np.sin(states[0,4]);rotation=np.array([[c,-s],[s,c]])
            errors=[];angles=[]
            for row in rows:
                index=int(np.searchsorted(states[:,0],row['observation_time_s']))
                candidates=[i for i in [index-1,index] if 0<=i<len(states)]
                index=min(candidates,key=lambda i:abs(states[i,0]-row['observation_time_s']))
                if abs(states[index,0]-row['observation_time_s'])>1e-6:continue
                actual=(states[index,1:3]-states[0,1:3])@rotation
                estimated=np.asarray(row['estimated_pose_se2'])
                errors.append(float(np.linalg.norm(actual-estimated[:2])))
                difference=estimated[2]-(states[index,4]-states[0,4])
                angles.append(float(abs(np.arctan2(np.sin(difference),np.cos(difference)))))
            if errors:localization=dict(scope='post_execution_GT_evaluation_only_not_policy_input',
                exact_time_matches=len(errors),position_median_m=float(np.median(errors)),
                position_p95_m=float(np.percentile(errors,95)),position_maximum_m=max(errors),
                yaw_p95_deg=float(np.rad2deg(np.percentile(angles,95))),yaw_maximum_deg=float(np.rad2deg(max(angles))))
    baseline=next((r['depth_v2']['departure_baseline'] for r in reversed(rows)
                   if r.get('depth_v2',{}).get('departure_baseline')),None)
    holds={}
    for row in rows:
        hold=row.get('depth_v2',{}).get('directional_evidence_hold')
        if hold and hold.get('started_s') is not None:
            holds[hold['started_s']]=hold
    return dict(case=folder.name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
        collisions=len(result['contacts']),frames=result['frames'],sim_seconds=result['sim_seconds'],
        wall_seconds=result.get('wall_seconds'),startup_native_drift_eval_only_m=startup_drift,
        localization_evaluation_only=localization,
        departure_baseline=baseline,directional_measured_holds=list(holds.values()),
        packet_goal_reuse_frames=sum(bool(r.get('depth_v2',{}).get('packet_goal_assessment',{}).get('reused_current_decision'))
                                    for r in rows if r.get('depth_v2',{}).get('packet_goal_assessment')),
        final_fixed_certificate_anchor=rows[-1].get('prior_anchor_se2'),
        maximum_native_distance_from_start_m=result['max_native_center_drift_m'],
        transitions=transitions,requested_by_stage={str(s):sum(r['stage']==s and any(r['command_vw']) for r in rows) for s in [1,2,3]},
        final_estimated_pose=rows[-1]['estimated_pose_se2'],timing_s=runtime,score=score,
        setup=read(folder/'verified_start_setup_eval_only.json') if (folder/'verified_start_setup_eval_only.json').exists() else None,
        brake_replay=read(folder.parent.parent/(folder.name+'_brake_audit.json')) if (folder.parent.parent/(folder.name+'_brake_audit.json')).exists() else None),rows


def build(root,final_round,original_round='synchronous_original_v19'):
    history=[];datasets=[];archives=[]
    for run in sorted(p for p in root.iterdir() if p.is_dir() and ((p/'experiment.json').exists() or (p/'preparation_failure.json').exists())):
        if (run/'preparation_failure.json').exists():
            failure=read(run/'preparation_failure.json')
            history.append(dict(round=run.name,tests=failure['passed_tests']+failure['failed_tests'],
                files=failure['source_files'],scope=failure['scope'],native_executions=0,
                cases=[dict(case='启动前检查',incomplete=True,outcome='检查失败：原生执行0',failure=failure)]))
            continue
        experiment=read(run/'experiment.json');cases=[]
        for name in experiment['cases']:
            folder=run/'native'/name
            if (folder/'result.json').exists():
                summary,rows=case_summary(folder)
                summary.update(measurement_model=experiment.get('measurement_model',
                    'original' if experiment.get('original_measurement_error_model_preserved',False) else 'ideal-rtx'),
                    physics_paused_for_inference=experiment.get('physics_paused_for_inference',False))
                cases.append(summary)
                if run.name in ('native_round_v1',final_round,original_round):
                    config=read(folder/'derived_config.json');maps=list((folder/'maps').glob('*.npz'))
                    cloud=current_cloud(folder,rows[-1],config);attach_floor_error_display(cloud,config);usable=[]
                    for path in sorted(maps):
                        with np.load(path,allow_pickle=False) as saved:
                            if 'v2_origin_xyz' in saved.files:usable.append(path)
                    layers,detail=(layered_maps(usable[-1],config) if usable else
                                   display_slices_without_map_cache(cloud,config,rows[-1]))
                    clip,frames=video(folder,root/(run.name+'_'+name+'.mp4'))
                    datasets.append(dict(round=run.name,summary=summary,maps=layers,map_snapshot=None if detail is None else
                        {k:detail[k] for k in ['sequence','time_s','pose','current_frame_display_only'] if k in detail},video=clip,video_frames=frames,
                        cloud=cloud,
                        boxes=config['robot']['collision_boxes_base'],horizontal_margin_m=.04,
                        trace=[[r['observation_time_s'],*r['estimated_pose_se2'],r['stage']] for r in rows]))
            elif (folder/'failure.json').exists():cases.append(dict(case=name,incomplete=True,failure=read(folder/'failure.json')))
            elif (folder/'progress.json').exists():cases.append(dict(case=name,incomplete=True,outcome='运行中：无完整评分',progress=read(folder/'progress.json')))
            closed=(folder/'result.json').exists() or (folder/'failure.json').exists()
            if run.name not in ('native_round_v1',final_round,original_round) and closed and any((folder/'rgb').glob('*.png')):
                clip,frames=video(folder,root/(run.name+'_'+name+'.mp4'))
                archives.append(dict(round=run.name,case=name,complete=(folder/'result.json').exists(),
                    video=clip,frames=frames,GT_trajectory_available=any((folder/f).exists() for f in ['states_eval_only.npy','states_eval_only_interrupted.npy']),
                    GT_prefix_only=(folder/'states_eval_only_interrupted.npy').exists() and not (folder/'states_eval_only.npy').exists(),
                    RGBD_estimated_trajectory_preserved=(folder/'decisions.jsonl').exists()))
        history.append(dict(round=run.name,tests=experiment['engineering_tests'],files=experiment['source_files'],
            scope=experiment['scope'],physics_paused=experiment.get('physics_paused_for_inference',False),
            native_executions=len(cases),cases=cases))
    completion=root/final_round/'completion_receipt.json'
    payload=dict(history=history,datasets=datasets,archive_videos=archives,final_round=final_round,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        selected_completion=read(completion) if completion.exists() else None,
        calibration=read(root/'calibration_v1/calibration.json'),
        original_error_start_component=read(root/'original_error_start_component.json') if (root/'original_error_start_component.json').exists() else None,
        final_experiment=read(root/final_round/'experiment.json'),
        final_scheduler_migration=read(root/final_round/'scheduler_migration.json') if (root/final_round/'scheduler_migration.json').exists() else None,
        original_experiment=read(root/original_round/'experiment.json') if (root/original_round/'experiment.json').exists() else None,
        telemetry_component=read(root/'telemetry_compaction_component.json') if (root/'telemetry_compaction_component.json').exists() else None,
        proof_kernel_component=read(root/'necessary_samples_component.json') if (root/'necessary_samples_component.json').exists() else None,
        partial_certificate_diagnosis=read(root/'fixed_certificate_partial_body_diagnosis.json') if (root/'fixed_certificate_partial_body_diagnosis.json').exists() else None,
        fixed_start_floor_visibility_bound=read(root/'fixed_start_floor_visibility_bound.json') if (root/'fixed_start_floor_visibility_bound.json').exists() else None,
        current_defaults_changed=False,real_Femto_calibrated=False,hardware_realtime_accepted=False,
        original_results_rewritten=False,six_repeats_started=False,original36_started=False)
    write(root/'navigation_v3_summary.json',payload|{'datasets':[{k:v for k,v in d.items() if k not in ('video','cloud','trace','maps')} for d in datasets],
        'archive_videos':[{k:v for k,v in d.items() if k!='video'} for d in archives]})
    template=ROOT/'depth_method/assets/depth_v2_verified_start_report.html'
    report=root/'Depth_V2_Verified_Start_Report.html'
    report.write_text(template.read_text().replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')))
    write(root/'report_inventory.json',dict(report=str(report.relative_to(ROOT)),sha256=digest(report),standalone=True,
        generator_sha256=digest(Path(__file__)),template_sha256=digest(template),
        videos=[dict(round=d['round'],case=d['summary']['case'],frames=d['video_frames']) for d in datasets]+
               [{k:v for k,v in d.items() if k!='video'} for d in archives]))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--final-round',required=True)
    p.add_argument('--original-round',default='synchronous_original_v19')
    a=p.parse_args();print(build(a.root.resolve(),a.final_round,a.original_round))
