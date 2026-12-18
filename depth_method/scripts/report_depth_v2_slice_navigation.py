"""Actual v2 runs, component timing, measured slices and complete source video."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(Path(__file__).resolve().parent)]
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbdnav.contracts import project_depth,transform,pose_matrix,base_from_optical
from report_depth_v2 import video


def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(values,scale=1.):
    a=np.asarray(values,float)*scale
    return None if not len(a) else dict(count=len(a),p50=float(np.median(a)),p95=float(np.percentile(a,95)),
        p99=float(np.percentile(a,99)),maximum=float(a.max()))


def layered_maps(path,config):
    with np.load(path,allow_pickle=False) as saved:
        a={k:saved[k] for k in saved.files}
    maps=[];origin=a['v2_origin_xyz'][:2];res=float(a['v2_resolution_xyz'][0]);pose=a['pose']
    for index in range(2):
        key=f'body_{index}';occupied=a[key+'_occupied'];free=a[key+'_free'];pending=a[key+'_pending']
        uncertain=a.get(key+'_measurement_uncertainty',np.zeros_like(occupied))
        pixels=np.full((*occupied.shape,3),[145,151,158],np.uint8)
        pixels[free]=[44,163,91];pixels[pending]=[172,151,205];pixels[uncertain]=[230,160,41];pixels[occupied]=[211,72,66]
        low=np.maximum(0,np.floor((pose[:2]-2-origin)/res).astype(int));high=np.minimum(occupied.shape,np.ceil((pose[:2]+2-origin)/res).astype(int))
        crop=pixels[low[0]:high[0],low[1]:high[1]];size=600
        image=Image.fromarray(np.flipud(crop.transpose(1,0,2))).resize((size,size),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(image)
        def point(xy):
            uv=(np.asarray(xy)-origin)/res-low
            return float(uv[0]/(high[0]-low[0])*size),float(size-uv[1]/(high[1]-low[1])*size)
        if 'v2_fixed_start_anchor' in a:
            anchor=a['v2_fixed_start_anchor'][:2];radius=float(a['v2_fixed_start_radius_m'])
            angles=np.arange(65)*2*np.pi/64
            circle=[point(anchor+radius*np.array([np.cos(t),np.sin(t)])) for t in angles]
            for j in range(0,64,2):draw.line(circle[j:j+2],fill=(41,118,211),width=2)
        for row in a.get('v2_exact_body_query_rows',np.empty((0,4))):
            if row[3]:
                px,py=point(row[:2]);draw.ellipse((px-3,py-3,px+3,py+3),outline='white',width=2)
        b=config['robot']['collision_boxes_base'][index];half=np.array(b['size'][:2])/2+.04
        c,s=np.cos(pose[2]),np.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
        local=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half+b['center'][:2]
        corners=local@rot.T+pose[:2];outline=[point(xy) for xy in corners]
        draw.line(outline+[outline[0]],fill='white',width=3)
        draw.line([point(pose[:2]),point(pose[:2]+.35*np.array([c,s]))],fill=(28,62,108),width=4)
        buffer=io.BytesIO();image.save(buffer,format='PNG')
        maps.append(dict(name='底座层' if index==0 else '上身层',height=a[key+'_height_m'].tolist(),
            image='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode(),
            measured_columns=int(occupied.sum()),uncertainty_only_columns=int(uncertain.sum()),
            qualified_free_columns=int(free.sum()),unknown_columns=int(a[key+'_unknown'].sum())))
    detail=read_json_array(a,'v2_current_required_volume_json')
    ijk=a['occupied_ijk'];centers=np.column_stack((a['origin']+(ijk[:,:2]+.5)*float(a['resolution']),a['z'][ijk[:,2]]))
    if len(centers)>20000:centers=centers[np.linspace(0,len(centers)-1,20000).astype(int)]
    return maps,dict(sequence=int(a['sequence']),time_s=float(a['time_s']),pose=pose.tolist(),
        diagnosis=detail,stats=read_json_array(a,'depth_v2_stats_json'),
        support=read_json_array(a,'v2_observed_support_json'),
        slice_index=read_json_array(a,'v2_measured_height_slice_stats_json'),voxel_centers=centers.tolist())


def read_json_array(arrays,name):return json.loads(str(arrays[name])) if name in arrays else None


def current_cloud(folder,row,config):
    seq=row['observation_sequence'];stamp=row['observation_time_s']
    frame=NativeFrame(np.asarray(Image.open(folder/'rgb'/f'{seq:06d}.png').convert('RGB')),
        np.load(folder/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
    adapter=NativeAdapter(config);aligned=adapter.aligned_depth_grid(frame)
    points=project_depth(aligned.depth_m,config['camera'],stride=1)
    points=points[points[:,2]<=config['mapping']['integration_max_depth_m']]
    points=transform(points,pose_matrix(row['estimated_pose_se2'])@base_from_optical(config['camera']))
    _,ids=np.unique(np.floor(points/.015).astype(int),axis=0,return_index=True)
    if len(ids)>25000:ids=ids[np.linspace(0,len(ids)-1,25000).astype(int)]
    return dict(sequence=seq,points=points[ids].tolist(),original_valid_points=len(points),
        display_points=len(ids),display_only_downsampling=True,source_pose=row['estimated_pose_se2'])


def build(root):
    run=root/'native_round';audit=read(run/'system_audit.json');experiment=read(run/'experiment.json')
    benchmark=read(root/'component_benchmark/benchmark.json');datasets=[];videos=[];summary=[]
    for item in audit['cases']:
        if item.get('infrastructure_failure'):continue
        folder=run/'native'/item['case'];result=read(folder/'result.json');config=read(folder/'derived_config.json')
        rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
        processed=[json.loads(s) for s in (folder/'system/processed_decisions.jsonl').read_text().splitlines()]
        maps,detail=layered_maps(sorted((folder/'maps').glob('*.npz'))[-1],config)
        video_data,frame_count=video(folder,root/(item['case']+'.mp4'))
        timings={name:stats([r['computation_timings_s'][name] for r in rows if name in r.get('computation_timings_s',{})],1000)
            for name in ['sensor_alignment_s','localization_s','mapping_s','planning_and_control_s',
                         'final_lease_check_s','v2_final_index_sync_s','total_s']}
        entry=dict(case=item['case'],outcome=result['outcome'],strict=item['score']['strict_success'],
            practical=item['score']['practical_success'],collisions=len(result['contacts']),
            sim_seconds=result['sim_seconds'],wall_seconds=result['wall_seconds'],captured_frames=item['captured_frames'],
            driver_consumed_decisions=len(rows),worker_processed_decisions=len(processed),
            accepted_nonzero=item['accepted_nonzero_packets'],requested_nonzero=sum(any(r['command_vw']) for r in rows),
            nonzero_control_ticks=item['nonzero_control_ticks'],maximum_native_center_drift_m=result['max_native_center_drift_m'],
            native_rotation_rad_evaluation_only=result['native_rotation_rad_evaluation_only'],
            stage2_entered=any(r['stage']>=2 for r in rows),panorama_handover_s=result.get('panorama_handover_s'),
            semantic_calls=item['semantic_calls'],capture_to_decision_ms=stats([r['system_capture_age_s'] for r in rows],1000),
            capture_to_policy_ingress_ms=stats([r['policy_ingress_wall_monotonic_s']-r['observation_wall_monotonic_s']
                for r in rows],1000),
            decision_to_control_admission_ms=stats([r['control_admission_wall_s']-r['decision_wall_monotonic_s']
                for r in rows if r.get('control_admission_wall_s') is not None],1000),
            processing_ms=timings,control=result['control'],source_clock_audit=item['source_clock_and_artifact_audit_passed'],
            full_motion_replay=item['brake_replay'],final_map=dict(detail,voxel_centers=None),
            original_command_lease_s=config['execution']['command_lease_s'],
            maximum_actual_route_length_m=max([float(r.get('stage2_route',{}).get('length_m',0.))
                for r in rows if isinstance(r.get('stage2_route'),dict)]+[0.]))
        summary.append(entry)
        complete=root/'complete_causal_diagnosis'/(item['case']+'.json')
        if complete.exists():
            offline=read(complete)
            entry['post_stop_complete_diagnosis']={key:offline[key] for key in (
                'scope','tracked_sources','sequence','observation_time_s','runtime_soft_budget_s',
                'diagnostic_soft_budget_s','diagnostic_record_limit','diagnosis','index','native_executions')}
        datasets.append(dict(summary=entry,maps=maps,video=video_data,frame_count=frame_count,
            cloud=current_cloud(folder,processed[-1],config),voxel_centers=detail['voxel_centers'],
            boxes=config['robot']['collision_boxes_base'],
            trace=[dict(t=r['observation_time_s'],stage=r['stage'],status=r['status'],
                age_ms=r['system_capture_age_s']*1000,command=r['command_vw']) for r in rows]))
        videos.append(dict(case=item['case'],frames=frame_count,all_captured_RGB_frames=True))
    final=dict(revision='rgbd-v2-slice-navigation-dev-v2',scope='two_original_start_native_development_not_heldout',
        engineering_tests=experiment['engineering_tests'],frozen_runtime_files=experiment['source_files'],
        native_executions=len(summary),strict_successes=sum(c['strict'] for c in summary),
        practical_successes=sum(c['practical'] for c in summary),collisions=sum(c['collisions'] for c in summary),
        cases=summary,component_benchmark=benchmark,navigation_accepted=audit['navigation_acceptance'],
        six_repeats_started=False,original36_started=False,original_capture_conditions_kept=True,
        nominal_clearance_is_not_measured=True,vertical_measurement_error_shrunk=False,
        realtime_accepted=False,default_changed=False)
    write(root/'navigation_v2_summary.json',final)
    template=(ROOT/'depth_method/assets/depth_v2_navigation_report.html').read_text()
    payload=dict(datasets=datasets,summary=final)
    report=template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    path=root/'Depth_V2_Navigation_v2_Report.html';path.write_text(report)
    receipt=dict(report=str(path.relative_to(ROOT)),report_sha256=sha(path),videos=videos,
        standalone=True,external_network_required=False,generator_sha256=sha(Path(__file__).resolve()),
        template_sha256=sha(ROOT/'depth_method/assets/depth_v2_navigation_report.html'))
    write(root/'report_inventory.json',receipt);return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    print(json.dumps(build(p.parse_args().root.resolve()),ensure_ascii=False))
