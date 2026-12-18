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
    runtime=config['development']['stage2_navigation']['depth_v2'].get('runtime_execution',{})
    cooperative=runtime.get('cooperative_engine_driver',False)
    pump=None;physics_clock=None;relay=None;render_intervals=[];next_capture_s=0.;next_progress_wall=0.
    async def enqueue_archive(function,*args):
        capacity=runtime.get('archive_queue_capacity',6) if cooperative else 6
        while len(archive_jobs)>=capacity:
            if archive_jobs[0].done():archive_jobs.pop(0).result()
            else:await asyncio.sleep(.002)
        archive_jobs.append(archive.submit(function,*args))
    def write_decision(path,text):
        # Own the handle in the archive thread, including exception cleanup.
        with path.open('a') as stream:stream.write(text)
    def observe_write(row,current):
        nonlocal outcome,max_drift,true_rotation,last_yaw
        pos,quat,yaw,velocity,angular=current
        true_rotation+=np.arctan2(np.sin(yaw-last_yaw),np.cos(yaw-last_yaw));last_yaw=yaw
        max_drift=max(max_drift,float(np.linalg.norm(pos[:2]-origin[:2])))
        control_rows.append(row)
        rows.append([row['sim_time_s'],*pos.tolist(),yaw,*row['applied_vw']])
        if contacts or box_hits(pos[:2],yaw):outcome='collision';return False
        return True
    try:
        ready_deadline=time.perf_counter()+60.
        while not (out/'system/ready.json').exists() or not control.ready:
            client.poll()
            if time.perf_counter()>ready_deadline:raise TimeoutError('Camera navigation worker readiness timeout')
            await asyncio.sleep(.02)
        began=time.perf_counter();next_tick=began
        if cooperative:
            from .native_pump import NativeActuationPump,backend_step_clock
            import omni.physics.core
            from pxr import Sdf
            scene_id=int(physics_schema_tools.sdfPathToInt(Sdf.Path('/World/PhysicsScene')))
            physics_clock=backend_step_clock(omni.physics.core.get_physics_interface(),
                omni.physics.core.get_physics_simulation_interface(),scene_id,simulation.get_physics_dt)
            if runtime.get('early_execution_publication',False):
                from .execution_packet import ExecutionRelay
                relay=ExecutionRelay(client)
            pump=NativeActuationPump(control,state,
                lambda rates:robot.set_dof_velocity_targets([rates],dof_indices=dofs),
                lambda:simulation.step(steps=4,update_fabric=True),observe=observe_write,
                sim_clock=physics_clock,before_tick=None if relay is None else relay.tick)
            pump.start()
        with (out/'decisions.jsonl').open('w') as decision_log, (out/'control.jsonl').open('w') as control_log:
            import itertools
            for iteration in itertools.count():
                if pump is None:
                    if iteration>int(30*job['duration_s']):break
                    while time.perf_counter()<next_tick:await asyncio.sleep(min(.005,next_tick-time.perf_counter()))
                    tick=iteration;t=tick/30
                else:
                    pump.check();tick=pump.steps;t=pump.sim_time_s
                    if t>=job['duration_s'] or not pump.running:break
                p,q,angle,v,w=state()
                if pump is None:
                    true_rotation+=np.arctan2(np.sin(angle-last_yaw),np.cos(angle-last_yaw));last_yaw=angle
                    max_drift=max(max_drift,float(np.linalg.norm(p[:2]-origin[:2])))
                if contacts or box_hits(p[:2],angle):outcome='collision';break
                if (pump is None and tick%3==0) or (pump is not None and t>=next_capture_s):
                    next_capture_s=t+.1
                    capture_applied=control.applied.copy()
                    captured=time.perf_counter();before_writes=0 if pump is None else len(pump.rows)
                    await render();color,z=capture()
                    if pump is not None:
                        pump.check()
                        render_intervals.append(dict(start_wall_s=captured,end_wall_s=time.perf_counter(),
                            start_sim_s=t,end_sim_s=pump.sim_time_s,
                            actual_write_calls=len(pump.rows)-before_writes,cooperative_not_hard_realtime=True))
                    valid=np.isfinite(z)&(z>=.25)&(z<=2.88);z=z.copy();z[~valid]=np.nan
                    if archive is None:save_frame(frames,color,z)
                    else:
                        await enqueue_archive(save_frame,frames,color,z)
                    client.submit(frames,t,captured,capture_applied,color,z);frames+=1
                packet=client.poll();accepted=None
                if packet is not None:
                    packet['native_actuation']=True;packet['native_received_wall_monotonic_s']=time.perf_counter()
                    receipt=None if relay is None else relay.receipt(packet['observation_sequence'])
                    if receipt is None:receipt=await control.offer_async(packet)
                    accepted=receipt['accepted']
                    packet['system_receiver_accepted']=accepted
                    packet['system_receiver_reason']=receipt['reason']
                    packet['control_admission_wall_s']=receipt['admission_wall_s']
                    if cooperative:await enqueue_archive(write_decision,out/'decisions.jsonl',json.dumps(packet)+'\n')
                    else:decision_log.write(json.dumps(packet)+'\n');decision_log.flush()
                    decisions.append(packet);last_packet=packet
                    if packet['stage']>=2 and handover is None:handover=t
                    if packet['terminal']:
                        if packet['status']=='arrived_rgbd_confirmed' and (
                                not accepted or np.max(abs(control.applied))>=.005 or
                                np.max(abs(receipt['control_applied_vw']))>=.005 or
                                cooperative and not 0<=time.perf_counter()-packet['observation_wall_monotonic_s']<packet['valid_for_s']):
                            outcome='arrival_confirmation_not_current_and_stopped';break
                        if packet['status']=='arrived_rgbd_confirmed' and case.get('warmup_category') and client.leg==0:
                            score=score_surface([*p[:2],angle],definitions[client.category],config['robot']['collision_boxes_base'],packet['status'],contacts)
                            leg_results.append(dict(category=client.category,outcome=packet['status'],sim_s=t,evaluation=score))
                            if pump is not None:await pump.halt()
                            client.set_goal(case['target']);control.close();control=create_control(client.leg)
                            if pump is not None:
                                deadline=time.perf_counter()+15.
                                while not control.ready:
                                    if time.perf_counter()>deadline:raise TimeoutError('Next-leg control readiness')
                                    await asyncio.sleep(.01)
                                pump.replace_control(control);pump.start()
                            atomic_json(out/'continuous_handover_eval_only.json',dict(source_evaluation=score,new_start_prior_added=False,
                                original_prior_anchor_retained=True,GT_metric_not_input_to_policy=True,teleport=False))
                        else:outcome=packet['status'];break
                if pump is not None:
                    # This task may wait on capture/admission. Only the engine
                    # pump owns wheel writes, feedback and physics steps.
                    if time.perf_counter()>=next_progress_wall:
                        next_progress_wall=time.perf_counter()+1.
                        await enqueue_archive(atomic_json,out/'progress.json',dict(status='running',case=case['id'],
                            sim_s=pump.sim_time_s,frames=frames,processed_decisions=len(decisions),
                            stage=None if last_packet is None else last_packet['stage'],
                            policy_status='worker_pending' if last_packet is None else last_packet['status'],
                            cooperative_engine_driver=True,real_time_accepted=False))
                    await asyncio.sleep(.001)
                    continue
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
            if pump is not None:
                await pump.halt()
                # File handles stay open until every queued immutable log/frame
                # is archived, after wheel targets have been set to zero.
                for future in archive_jobs:await asyncio.wrap_future(future)
                archive_jobs.clear()
        if pump is not None:
            await pump.halt()
            t=pump.sim_time_s
            with (out/'control.jsonl').open('w') as control_log:
                for row in pump.rows:control_log.write(json.dumps(row)+'\n')
            atomic_json(out/'render_driver_intervals.json',render_intervals)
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
        result['cooperative_engine_driver']=cooperative
        result['native_wheel_transport_render_bound']=True  # shared engine OS thread
        result['native_writer_waits_for_render_await']=not cooperative
        result['native_writes_during_render_await']=sum(r['actual_write_calls'] for r in render_intervals)
        result['OS_thread_realtime_guarantee']=False
        atomic_json(out/'result.json',result)
        atomic_json(out/'completion_receipt.json',dict(status='complete',case=case['id'],outcome=outcome,
            source_time_clock=result['source_time_clock'],native_startup_executions=1,complete_navigation_executions=1,
            raw_capture_frames=frames,processed_policy_decisions=len(decisions),physics_paused_for_policy_inference=False))
        atomic_json(out/'progress.json',dict(status='complete',outcome=outcome))
        return result
    finally:
        try:
            if pump is not None:await pump.halt()
        finally:
            if physics_clock is not None:physics_clock.close()
            try:
                control.stop();robot.set_dof_velocity_targets([[0,0]],dof_indices=dofs)
            finally:
                try:client.close()
                finally:
                    control.close()
                    if archive is not None:
                        archive.shutdown(wait=True)
                        for future in archive_jobs:future.result()
