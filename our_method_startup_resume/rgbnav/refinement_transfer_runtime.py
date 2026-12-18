"""Native physics ablation of complete SLAM handoff, MPC timing and recovery."""
import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import runpy
import sys
import time
import traceback
import numpy as np
from wamnav.isaac_runtime import configure_sensors,measured_state,save_observation
from wamnav.client import PolicyClient
from rgbnav.evaluation import sha256


def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)


async def run(folder_path,case_index,policy_port):
    import omni.physx
    root=Path(folder_path);out=root/f'eval_{case_index}';out.mkdir(exist_ok=True);began=time.time()
    try:
        manifest=json.loads((root/'manifest.json').read_text());case=manifest['cases'][case_index];cfg=manifest['adapter_config']
        capture=runpy.run_path(str(Path(manifest['source_batch'])/'runtime_snapshot/parallel_navigation_capture.py'))
        worker=capture['ParallelPilot'](manifest['workspace'],manifest['source_batch']);await configure_sensors(worker,capture,manifest)
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'our_method'))
        from rgbnav.isaac_lidar import C1Simulator
        from rgbnav.motion_lease import LeasedExecutor
        from rgbnav.evaluation import initial_state_errors,yaw,wrap
        robot=await worker.initialize_wave([case['task']]);indices=robot.get_dof_indices(['LeftWheelJoint','RightWheelJoint'])
        laser=C1Simulator(worker.stage,worker.prefixes[0]+worker.config['base_path'].removeprefix('/World'),cfg)
        async def reset(state):
            nonlocal robot,indices
            # Reinitialize the USD root at the intended station before creating
            # the physical articulation. A raw tensor teleport immediately
            # after the first render can otherwise be overwritten by PhysX's
            # original root placement on the next physics tick.
            task=copy.deepcopy(case['task']);task['start_xy']=state[2:4].tolist()
            task['start_yaw']=float(yaw(state[5:9]))
            robot=await worker.initialize_wave([task]);indices=robot.get_dof_indices(['LeftWheelJoint','RightWheelJoint'])
            robot.set_world_poses(positions=[state[2:5]],orientations=[state[5:9]])
            robot.set_dof_positions([state[15:17]]);robot.set_dof_velocities([state[17:19]])
            robot.set_velocities(linear_velocities=[state[9:12]],angular_velocities=[state[12:15]])
            robot.set_dof_velocity_targets(np.zeros((1,2)),dof_indices=indices)
        async def observe():
            before=capture['SimulationManager'].get_simulation_time()
            await capture['rep'].orchestrator.step_async(delta_time=0,rt_subframes=2,pause_timeline=False)
            assert abs(capture['SimulationManager'].get_simulation_time()-before)<1e-6
            rgb=np.asarray(worker.reconstruct_rgb(capture['as_numpy'](worker.sensors[0].get_data('rgb')[0]),worker.quality)).copy()
            assert rgb.shape==(480,640,3) and rgb.mean()>20
            return rgb
        # Offline multi-view station teaching. Placement uses simulator pose;
        # only measured RGB/scans cross RPC. Teaching transforms are independently
        # recovered from scans by the service, never sent as numeric coordinates.
        reference=np.asarray(case['initial_state']).copy();goal=case['task']['target']
        reference[2:4]=goal['goal_xy'];reference[5:9]=[np.cos(goal['goal_yaw']/2),0,0,np.sin(goal['goal_yaw']/2)]
        teaching_images=[];teaching_scans=[];teaching_records=[]
        refdir=out/'station_reference';refdir.mkdir();(refdir/'rgb').mkdir()
        for view,offset in enumerate([0.,-.10,-.18]):
            taught=reference.copy();taught[2:4]+=offset*np.array([np.cos(goal['goal_yaw']),np.sin(goal['goal_yaw'])])
            await reset(taught);image=await observe();_,scan=laser.capture(robot,0.)
            teaching_images.append(image);teaching_scans.append(scan['ranges_m']);save_observation(refdir,view,image)
            teaching_records.append(dict(view=view,initialization_for_teaching_only=taught.tolist(),
                overlaps_evaluation_only=worker.check_overlap(taught[2:5],taught[5:9])))
        teaching_images=np.stack(teaching_images);teaching_scans=np.stack(teaching_scans)
        np.savez_compressed(refdir/'scans.npz',ranges_m=teaching_scans)
        write(refdir/'teaching.json',dict(source='offline simulated multi-view station teaching',
            policy_reference_fields=['teaching_RGB','teaching_C1_ranges'],numeric_teaching_pose_sent=False,
            views=teaching_records,scan_sha256=sha256(refdir/'scans.npz')))
        handoff=dict(np.load(case['handoff_arrays']))
        client=PolicyClient(port=policy_port);results=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for mode in manifest['handoff_protocol']['variants']:
                ep=out/mode;(ep/'rgb').mkdir(parents=True);(ep/'lidar').mkdir();states=[];obs=[];jobs=[];contacts=[];overlaps=[]
                expected=np.asarray(case['initial_state']);await reset(expected);command=np.zeros(2)
                agreement=initial_state_errors(measured_state(robot,0,command),expected)
                if not agreement['passed']:raise ValueError('Terminal reset differs from frozen initialization')
                laser.random=np.random.default_rng(cfg['lidar']['seed']);laser.sequence=0
                reset_reply=client.call(dict(op='reset',mode=mode),dict(teaching_rgb=teaching_images,teaching_ranges_m=teaching_scans,**handoff))
                write(ep/'reset_reply.json',reset_reply)
                controller=LeasedExecutor(cfg['execution'],reset_reply['epoch']);prediction={};frame=0;visible_count=0
                def contact(headers,data):
                    for header in headers:
                        paths=[str(capture['PhysicsSchemaTools'].intToSdfPath(x)) for x in (header.actor0,header.actor1)]
                        if any(x.startswith(worker.prefixes[0]+'/L1Air/') for x in paths) and any('/Kitchen/' in x and 'Kitchen_Ground' not in x for x in paths):contacts.append(paths)
                subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact)
                stop_requested=None;stop_reason=None
                for step in range(3721):
                    stamp=step/120;state=measured_state(robot,step,command)
                    if states and np.linalg.norm(state[2:4]-states[-1][2:4])>.003:
                        raise RuntimeError('Infrastructure: physical root jumped after reset')
                    if step%12==0:
                        rgb=await observe();_,scan=laser.capture(robot,stamp)
                        np.savez_compressed(ep/'lidar'/f'frame_{frame:06d}.npz',ranges_m=scan['ranges_m'],time_s=stamp)
                        jobs.append(pool.submit(save_observation,ep,frame,rgb))
                        pixels,_=worker.read_visibility(worker.sensors[1],goal['name']);visible_count=visible_count+1 if pixels>=25 else 0
                        radius=worker.config['wheel_radius_m'];track=worker.config['wheel_track_m'];wv=state[17:19]
                        measured=np.array([wv.mean()*radius,(wv[1]-wv[0])*radius/track])
                        prediction=client.call(dict(op='step',time_s=stamp),dict(rgb=rgb,lidar_ranges_m=scan['ranges_m'],wheel_vw=measured,applied_vw=command.copy()))
                        if stop_requested is None and (prediction.get('failure') or prediction.get('terminal') or stamp>=30.):
                            stop_requested=stamp;stop_reason=prediction.get('failure') or ('terminal' if prediction.get('terminal') else 'timeout')
                        if stop_requested is not None:
                            prediction['command_vw']=[0.,0.];prediction['command_lease']['command_vw']=[0.,0.]
                        obs.append(dict(index=frame,time_s=stamp,rgb=f'rgb/frame_{frame:06d}.png',policy_prediction=prediction,
                            target_pixels_evaluation_only=int(pixels),model_input_keys=['rgb','lidar_ranges_m','wheel_vw','applied_vw'],oracle_sent_to_policy=False))
                        if not controller.lease.offer(prediction['command_lease'],stamp):raise ValueError('Invalid command lease')
                        frame+=1;write(out/'status.json',dict(phase='evaluating',mode=mode,case=case['id'],time_s=stamp,completed=len(results),wall_s=time.time()-began))
                    if step%4==0:
                        _,desired=controller.step(None,stamp,command,float(np.linalg.norm(state[9:11])),float(state[14]))
                        command+=np.clip(desired-command,[-.02,-.05],[.02,.05]);overlaps.extend(worker.check_overlap(state[2:5],state[5:9]))
                    state[-2:]=command;states.append(state)
                    if contacts or overlaps:break
                    if stop_requested is not None and stamp-stop_requested>=.6-1e-8 and np.linalg.norm(state[9:11])<.02 and abs(state[14])<.05:break
                    v,w=command;robot.set_dof_velocity_targets([[(v-w*track/2)/radius,(v+w*track/2)/radius]],dof_indices=indices)
                    capture['SimulationManager'].step(update_fabric=True)
                robot.set_dof_velocity_targets(np.zeros((1,2)),dof_indices=indices);subscription=None
                for job in jobs:await asyncio.to_thread(job.result)
                np.savez_compressed(ep/'trajectory.npz',states=np.asarray(states));(ep/'observations.jsonl').write_text(''.join(json.dumps(o)+'\n' for o in obs))
                final=states[-1];position=float(np.linalg.norm(final[2:4]-goal['goal_xy']));heading=float(abs(wrap(yaw(final[5:9])-goal['goal_yaw'])))
                settled=np.linalg.norm(final[9:11])<.02 and abs(final[14])<.05;safe=not contacts and not overlaps
                strict=bool(safe and settled and visible_count>=2 and stop_reason=='terminal' and position<=.08 and heading<=.12)
                fine=bool(strict and position<=.03 and heading<=.05)
                outcome=('success' if strict else 'collision' if not safe else ('stopped_off_goal' if stop_reason=='terminal' else stop_reason or 'timeout'))
                result=dict(case_id=case['id'],mode=mode,status='completed',strict_success=strict,fine_success=fine,
                    position_error_m=position,heading_error_rad=heading,duration_sim_s=float(final[1]),frames=frame,
                    contacts=contacts,overlaps=sorted(set(overlaps)),settled=bool(settled),target_visible=visible_count>=2,
                    terminal=stop_reason=='terminal',failure=None if stop_reason=='terminal' else stop_reason,initial_state_agreement=agreement,
                    policy_uses_world_pose=False,goal_coordinates_sent_to_policy=False,registered_station_references=True,
                    source_handoff=case['handoff_source'],handoff_payload_sha256=sha256(Path(case['handoff_arrays'])),automatic_retries=0,paired_scan_rng_reset=True,recorded_braking_tail=True,
                    outcome=outcome,
                    hashes={n:sha256(ep/n) for n in ['trajectory.npz','observations.jsonl']})
                write(ep/'result.json',result);results.append(result)
        client.close();worker.timeline.pause();worker.timeline.commit()
        write(out/'result.json',dict(status='completed',trials=results,case=case['id'],wall_s=time.time()-began))
        write(out/'status.json',dict(phase='completed',completed=len(results)))
    except BaseException:
        write(out/'error.json',dict(traceback=traceback.format_exc()));raise
