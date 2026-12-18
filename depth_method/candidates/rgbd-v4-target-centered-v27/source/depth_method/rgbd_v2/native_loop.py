"""Native driver loop. Evaluation geometry never enters the worker mailbox."""
import asyncio
import json
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from .system import NavigationWorkerClient,atomic_json
from .control_process import ControlProcessClient


async def run_system_native(config,case,job,out,robot,dofs,state,render,capture,simulation,app,
                            box_hits,definitions,robot_root,physx_interface,physics_schema_tools):
    from evaluation.full36 import score_surface,task_score
    out=Path(out);contacts=[];rows=[];control_rows=[];decisions=[];leg_results=[]
    def obstacle(path):return path.startswith(('/World/Students/','/World/Workstations/')) or (
        path.startswith('/World/Room/') and path!='/World/Room/Floor')
    def contact(headers,data):
        for h in headers:
            paths=[str(physics_schema_tools.intToSdfPath(h.actor0)),str(physics_schema_tools.intToSdfPath(h.actor1))]
            if any(p.startswith(robot_root) for p in paths) and any(obstacle(p) for p in paths):contacts.append(paths)
    subscription=physx_interface.subscribe_contact_report_events(contact)
    for name in ('rgb','depth_mm','depth_f32','maps'): (out/name).mkdir(exist_ok=True)
    source_root=Path(job['policy_root'])
    client=NavigationWorkerClient(out/'system',config,case.get('warmup_category') or case['target'],
        [job.get('system_python','/home/ubuntu/isaacsim/_build/linux-x86_64/release/python.sh')],
        source_root/'scripts/serve_depth_v2_system.py',job['semantic_detector'],job.get('restore_session'))
    def create_control(leg):
        return ControlProcessClient(out/f'control_process_{leg}',config,client.epoch,
            [job.get('system_python','/home/ubuntu/isaacsim/_build/linux-x86_64/release/python.sh')],
            source_root/'scripts/serve_depth_v2_control.py')
    control=create_control(0);frames=0;last_packet=None;handover=None
    archive=ThreadPoolExecutor(max_workers=1) if client.hot_frames else None
    archive_jobs=[]
    def save_frame(sequence,color,z):
        Image.fromarray(color).save(out/'rgb'/f'{sequence:06d}.png',compress_level=1)
        np.save(out/'depth_f32'/f'{sequence:06d}.npy',z)
        valid=np.isfinite(z);mm=np.zeros(z.shape,np.uint16);mm[valid]=np.rint(z[valid]*1000).astype(np.uint16)
        Image.fromarray(mm).save(out/'depth_mm'/f'{sequence:06d}.png',compress_level=1)
    outcome='experiment_timeout';p,_,angle,_,_=state();origin=p.copy();max_drift=0.;true_rotation=0.;last_yaw=angle
    try:
        ready_deadline=time.perf_counter()+60.
        while not (out/'system/ready.json').exists() or not control.ready:
            client.poll()
            if time.perf_counter()>ready_deadline:raise TimeoutError('Camera navigation worker readiness timeout')
            await asyncio.sleep(.02)
        began=time.perf_counter();next_tick=began
        with (out/'decisions.jsonl').open('w') as decision_log, (out/'control.jsonl').open('w') as control_log:
            for tick in range(int(30*job['duration_s'])+1):
                while time.perf_counter()<next_tick:await asyncio.sleep(min(.005,next_tick-time.perf_counter()))
                t=tick/30;p,q,angle,v,w=state()
                true_rotation+=np.arctan2(np.sin(angle-last_yaw),np.cos(angle-last_yaw));last_yaw=angle
                max_drift=max(max_drift,float(np.linalg.norm(p[:2]-origin[:2])))
                if contacts or box_hits(p[:2],angle):outcome='collision';break
                if tick%3==0:
                    captured=time.perf_counter();await render();color,z=capture()
                    valid=np.isfinite(z)&(z>=.25)&(z<=2.88);z=z.copy();z[~valid]=np.nan
                    if archive is None:save_frame(frames,color,z)
                    else:
                        while len(archive_jobs)>=6:
                            if archive_jobs[0].done():archive_jobs.pop(0).result()
                            else:await asyncio.sleep(.002)
                        archive_jobs.append(archive.submit(save_frame,frames,color,z))
                    client.submit(frames,t,captured,control.applied.copy(),color,z);frames+=1
                packet=client.poll();accepted=None
                if packet is not None:
                    packet['native_actuation']=True;packet['native_received_wall_monotonic_s']=time.perf_counter()
                    receipt=await control.offer_async(packet);accepted=receipt['accepted']
                    packet['system_receiver_accepted']=accepted
                    packet['system_receiver_reason']=receipt['reason']
                    packet['control_admission_wall_s']=receipt['admission_wall_s']
                    decision_log.write(json.dumps(packet)+'\n');decision_log.flush();decisions.append(packet);last_packet=packet
                    if packet['stage']>=2 and handover is None:handover=t
                    if packet['terminal']:
                        if packet['status']=='arrived_rgbd_confirmed' and (
                                not accepted or np.max(abs(control.applied))>=.005 or
                                np.max(abs(receipt['control_applied_vw']))>=.005):
                            outcome='arrival_confirmation_not_current_and_stopped';break
                        if packet['status']=='arrived_rgbd_confirmed' and case.get('warmup_category') and client.leg==0:
                            score=score_surface([*p[:2],angle],definitions[client.category],config['robot']['collision_boxes_base'],packet['status'],contacts)
                            leg_results.append(dict(category=client.category,outcome=packet['status'],sim_s=t,evaluation=score))
                            client.set_goal(case['target']);control.close();control=create_control(client.leg)
                            atomic_json(out/'continuous_handover_eval_only.json',dict(source_evaluation=score,new_start_prior_added=False,
                                original_prior_anchor_retained=True,GT_metric_not_input_to_policy=True,teleport=False))
                        else:outcome=packet['status'];break
                applied=control.tick(float(np.linalg.norm(v[:2])),float(w[2]))
                robot.set_dof_velocity_targets([control.wheel_rates(applied)],dof_indices=dofs)
                control_row=dict(sim_time_s=t,wall_monotonic_s=control.ticks[-1],applied_vw=applied.tolist(),
                    measured_speed_m_s=float(np.linalg.norm(v[:2])),measured_yaw_rate_rad_s=float(w[2]),
                    source_sequence=None if last_packet is None else last_packet['observation_sequence'],
                    source_capture_wall_s=None if last_packet is None else last_packet['observation_wall_monotonic_s'],
                    packet_accepted=accepted,mailbox_reason=None if control.snapshot is None else control.snapshot.get('lease_reason'),
                    world_version=control.version,physics_continues_during_inference=True)
                control_log.write(json.dumps(control_row)+'\n');control_rows.append(control_row)
                rows.append([t,*p.tolist(),angle,*applied.tolist()]);simulation.step(steps=4,update_fabric=True)
                # Never catch up simulation faster than the lease clock after
                # an expensive render. A wall lease cannot cover extra sim time.
                next_tick=time.perf_counter()+1/30
                if tick%15==0:
                    await app.next_update_async()
                    atomic_json(out/'progress.json',dict(status='running',case=case['id'],sim_s=t,frames=frames,
                        processed_decisions=len(decisions),stage=None if last_packet is None else last_packet['stage'],
                        policy_status='worker_pending' if last_packet is None else last_packet['status'],
                        source_time_clock='independent_capture_clock',control=control.diagnostics()))
        control.stop();robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
        for _ in range(120):simulation.step(update_fabric=True)
        client.close();control.close();np.save(out/'states_eval_only.npy',np.asarray(rows))
        ep,eq,ey,ev,ew=state()
        score=score_surface([*ep[:2],ey],definitions[case['target']],config['robot']['collision_boxes_base'],outcome,contacts)
        if client.category!=case['target']:score['strict_success']=False;score['practical_success']=False
        atomic_json(out/'scoring_eval_only.json',task_score(score,leg_results,bool(case.get('warmup_category'))))
        completion=json.loads((out/'system/completion.json').read_text()) if (out/'system/completion.json').exists() else {}
        result=dict(scope=('independent_user_authorized_verified_20mm_start_development' if
            config['development']['stage2_navigation']['depth_v2'].get('verified_start',{}).get('enabled',False)
            else 'complete_depth_v2_system_original_conditions_development'),case=case['id'],
            outcome=outcome,sim_seconds=t,frames=frames,processed_decisions=len(decisions),contacts=contacts,
            max_native_center_drift_m=max_drift,native_rotation_rad_evaluation_only=float(true_rotation),
            last_decision=last_packet,lidar_used=False,GT_pose_or_scene_geometry_input_to_policy=False,
            native_startup_executions=1,complete_navigation_executions=1,panorama_handover_s=handover,
            semantic_detector_executed=job['semantic_detector'],semantic_calls=completion.get('semantic_calls',0),
            speed_rad_s=job['speed_rad_s'],leg_results=leg_results,wall_seconds=time.perf_counter()-began,
            source_time_clock='capture_monotonic_with_continuous_native_physics',control=control.diagnostics(),
            worker=completion,navigation_acceptance=False)
        atomic_json(out/'result.json',result)
        atomic_json(out/'completion_receipt.json',dict(status='complete',case=case['id'],outcome=outcome,
            source_time_clock=result['source_time_clock'],native_startup_executions=1,complete_navigation_executions=1,
            raw_capture_frames=frames,processed_policy_decisions=len(decisions),physics_paused_for_policy_inference=False))
        atomic_json(out/'progress.json',dict(status='complete',outcome=outcome))
        return result
    finally:
        control.stop();robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs);client.close();control.close()
        if archive is not None:
            archive.shutdown(wait=True)
            for future in archive_jobs:future.result()
