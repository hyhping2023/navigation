"""Fresh RTX views at selected poses; no route/physics execution or teleport claim."""
import copy
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent.with_name('v4_basin_local_20261117_v28')))
from replay_local import ROOT,CASE,PARENT,LoggedGraph,read,write,NativeFrame,WorkareaViewTrack,poll_entry,sha
OUT=Path(__file__).resolve().parent
from femto_dev.navigation import NativeAdapter
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes,translation_cover
from rgbd_v4.route_memory import route_proof
from local_policy import observation_choice

def planar(pose,z=0.):
    x,y,yaw=pose;c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,s,0.,0.],[-s,c,0.,0.],[0.,0.,1.,0.],[x,y,z,1.]])

def prepare_views():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));config=read(CASE/'derived_config.json')
    graph=LoggedGraph();adapter=NativeAdapter(config);track=WorkareaViewTrack(config,'sink',adapter,graph)
    for seq in (782,787):
        row=rows[seq];graph.update(row);stamp=row['observation_time_s']
        frame=NativeFrame(np.asarray(Image.open(CASE/'rgb'/f'{seq:06d}.png').convert('RGB')),
            np.load(CASE/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
        with np.load(OUT/'prompt_inference'/f'old_{seq:06d}_1.npz') as z:
            ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
        poll_entry(track,graph,row,frame,ds,78.1)
    assert track.fix is not None and track.fix['sequence']==787
    row=rows[790];graph.update(row);center=track.center();pose=np.asarray(row['estimated_pose_se2'])
    snap=CASE/'maps/000790.npz'
    with np.load(snap) as z:
        circle=CircleMap(z['single_free'],z['single_occupied'],z['origin'],float(z['resolution']),
            float(z['v3_circle_radius_m']),prior=(z['prior_anchor'],.5))
    v3=config['development']['stage2_navigation']['v3'];v4=config['development']['stage2_navigation']['v4']
    op=config['development']['stage2_navigation']['operable']
    reserve=v3['transit_tracking_reserve_m']+translation_cover(config['execution']['control_hz'],v3['transit_speed_m_s'],v3['exploration_speed_m_s'])
    routes=ReservedRoutes(circle,reserve)
    point,path,candidates=observation_choice(routes,center,pose,1.5,v4,op['clipped_view_lateral_limit_m'])
    assert point is not None and (path is None or route_proof(routes,path))
    selected=dict(point=point.tolist(),path=None if path is None else path.tolist(),
        radius_m=float(np.linalg.norm(point-center[:2])),center=center.tolist(),candidates=candidates,
        original_pose=pose.tolist(),map_sequence=790,map_sha256=sha(snap),target_source_sequence=787,
        route_executed=False,original_reserved_route_proof=True)
    first=json.loads(next((CASE/'camera_states_eval_only.jsonl').open()))
    basekey='/World/L1Air/DemoPhysics/Base';base=np.asarray(first['bodies'][basekey])
    # Known initial setup aligns estimated axes to USD solely to render cameras.
    # Neither this alignment nor any USD object coordinates enter point selection.
    yaw0=math.atan2(base[0,1],base[0,0]);xy0=base[3,:2]
    world_from_map=planar([*xy0,yaw0])
    inv=np.linalg.inv(base);views=[]
    # Fixed geometric grid, selected solely by the original causal map.
    oldviews=read(OUT.with_name('v4_basin_local_20261117_v28')/'static_view_plan.json')['views']
    oldpoints=[np.asarray(v['point']) for v in oldviews]
    angle=math.atan2(pose[1]-center[1],pose[0]-center[0]);desired=[]
    for radius in (1.5,1.2,1.8,1.0):
        for offset in (0.,-.15,.15,-.3,.3,-.45,.45,-.6,.6):
            q=center[:2]+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
            if min(np.linalg.norm(q-old) for old in oldpoints)<.05:continue
            if routes.clear(q) and routes.plan(pose,q) is not None:
                desired.append((f'r{radius:.1f}_a{offset:+.2f}',q))
    desired=desired[:12]
    assert len(desired)>=3,'Insufficient unseen feasible viewpoints; do not fabricate success'
    for label,q in desired:
        yaw=math.atan2(center[1]-q[1],center[0]-q[0])
        newbase=planar([*q,yaw],float(base[3,2]))@world_from_map
        delta=inv@newbase;request=copy.deepcopy(first)
        request.update(sequence=len(views),time_s=0.,policy_input=False,
            experiment='static_assumed_observation_pose_not_navigation',selected_estimated_pose=[*q,yaw])
        for c in request['cameras'].values():c['matrix']=(np.asarray(c['matrix'])@delta).tolist()
        for key,matrix in request['bodies'].items():request['bodies'][key]=(np.asarray(matrix)@delta).tolist()
        views.append(dict(label=label,request=request,point=q.tolist(),map_clear=True))
    write(OUT/'holdout_view_plan.json',dict(selected=selected,views=views,
        runtime_GT_input=False,known_initial_setup_for_rendering_only=True,
        no_station_USD_coordinates_used=True,actual_navigation=False))
    return views,config

def main():
    views,config=prepare_views();dest=OUT/'holdout_rtx';dest.mkdir(exist_ok=False)
    run=CASE.parents[1];compat=ROOT/'depth_method/compat/isaaclab3_sim62/renderer_service.py'
    cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(compat),'--output',str(dest),
        '--scene',str(run/'scene_input.usda'),'--camera-template',str(run/'camera_bootstrap.json'),
        '--backend','isaacsim_rtx','--audit-body-poses','--device','cuda:0',
        '--kit_args=--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false']
    command=['docker','exec','--user','ubuntu','-e','CUDA_VISIBLE_DEVICES=4','-e','OMP_NUM_THREADS=1',
        '-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c',
        'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)]
    with (OUT/'holdout_renderer.log').open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(OUT/'static_renderer_process.json',dict(pid=proc.pid,command=command,owner='this experiment'))
        try:
            start=time.monotonic()
            while not (dest/'ready.json').exists():
                if proc.poll() is not None:raise RuntimeError(f'Renderer exit {proc.returncode}')
                if time.monotonic()-start>900:raise TimeoutError('RTX initialization')
                time.sleep(.2)
            results=[]
            for i,view in enumerate(views):
                stem=f'{i:06d}';write(dest/(stem+'.request.json'),view['request']);start=time.monotonic()
                response=dest/(stem+'.response.npz')
                while not response.exists():
                    error=dest/(stem+'.error.json')
                    if error.exists():raise RuntimeError(error.read_text())
                    if proc.poll() is not None or time.monotonic()-start>120:raise RuntimeError('Static capture failed')
                    time.sleep(.01)
                with np.load(response) as z:
                    Image.fromarray(z['rgb']).save(dest/(stem+'.png'))
                    np.save(dest/(stem+'.depth.npy'),z['depth'])
                audit=read(dest/(stem+'.pose_audit.json'));assert audit['passed']
                results.append(dict(label=view['label'],stem=stem,body_pose_audit=audit))
                print(json.dumps(dict(view=view['label'],rendered=True)),flush=True)
            write(OUT/'static_render_validation.json',dict(completed=True,views=results,
                backend='isaacsim_rtx',runtime='Sim 6.2 / Lab 3',navigation_runs=0,
                source_scene_sha256=sha(run/'scene_input.usda'),
                original_intrinsics_and_materials=True,rendered_pose_is_not_executed_pose=True))
        finally:
            (dest/'STOP').touch()
            try:code=proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.terminate();code=proc.wait(timeout=15)
            write(OUT/'static_renderer_shutdown.json',dict(pid=proc.pid,returncode=code,exited=True))
    # These are additional model calls on NEW images, never retries of old images.
    from femto_dev.semantics import StationSAM
    import torch
    torch.cuda.set_device(5);torch.set_num_threads(2)
    config['development']['stage2_navigation']['target_centered_mode']=True
    config['development']['stage2_navigation']['semantic_experiment']=dict(
        enabled=True,target_prompts={'sink':['black container']},sink_parts={'enabled':False})
    model=StationSAM(config,'cuda:5');records=[];adapter=NativeAdapter(config)
    for result in results:
        stem=result['stem'];rgb=np.asarray(Image.open(dest/(stem+'.png')).convert('RGB'))
        depth=np.load(dest/(stem+'.depth.npy'))
        frame=NativeFrame(rgb,depth,0.,0.,0.,int(stem))
        found=model.detect(frame,'sink')
        np.savez_compressed(dest/(stem+'.masks.npz'),
            masks=np.stack([d['mask'] for d in found]) if found else np.empty((0,*rgb.shape[:2]),bool),
            scores=np.array([d['score'] for d in found]))
        _,cloud,*rest=adapter.project(frame)
        uv=rest[-2];inside=rest[-1];pixels=np.rint(uv[inside]).astype(int);ids=np.flatnonzero(inside)
        counts=[int(d['mask'][pixels[:,1],pixels[:,0]].sum()) for d in found]
        records.append(dict(label=result['label'],stem=stem,targets=len(found),
            scores=[float(d['score']) for d in found],valid_mask_depth_returns=counts,
            independent_stopped_pair_tested=False))
    write(OUT/'static_perception_validation.json',dict(completed=True,model_calls=len(records),
        prompt='black container',records=records,model_receipt=model.model.receipt,navigation_runs=0))
    print(json.dumps(records),flush=True)

if __name__=='__main__':main()
