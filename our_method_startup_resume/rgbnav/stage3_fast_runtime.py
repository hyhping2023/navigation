"""Reuse frozen native R16 stage-3 forks; only the MPC Jacobian is revised."""
import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import time
import traceback

import numpy as np
from wamnav.client import PolicyClient
from wamnav.isaac_runtime import configure_sensors, measured_state, save_observation
from .evaluation import initial_state_errors, sha256, yaw, wrap


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


async def run(folder_path,case_index,policy_port):
    import omni.physx
    from .isaac_lidar import C1Simulator
    from .motion_lease import LeasedExecutor
    root=Path(folder_path);out=root/f'eval_{case_index}';out.mkdir(exist_ok=True);began=time.time()
    try:
        manifest=json.loads((root/'manifest.json').read_text());case=manifest['cases'][case_index]
        cfg=manifest['adapter_config'];goal=case['task']['target']
        capture=runpy.run_path(str(Path(manifest['source_batch'])/'runtime_snapshot/parallel_navigation_capture.py'))
        worker=capture['ParallelPilot'](manifest['workspace'],manifest['source_batch'])
        await configure_sensors(worker,capture,manifest)
        robot=await worker.initialize_wave([case['task']])
        indices=robot.get_dof_indices(['LeftWheelJoint','RightWheelJoint'])
        laser=C1Simulator(worker.stage,worker.prefixes[0]+worker.config['base_path'].removeprefix('/World'),cfg)
        radius=worker.config['wheel_radius_m'];track=worker.config['wheel_track_m']
        async def reset(state):
            nonlocal robot,indices
            task=copy.deepcopy(case['task']);task['start_xy']=state[2:4].tolist();task['start_yaw']=float(yaw(state[5:9]))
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
            if rgb.shape!=(480,640,3) or rgb.mean()<20:raise RuntimeError('Invalid native RGB')
            return rgb
        client=PolicyClient(port=policy_port,timeout=240)
        reset_reply=client.call(dict(op='reset',category=goal['name']))
        write(out/'reset_reply.json',reset_reply)
        fork_data=json.loads((out/'fork.json').read_text())
        physical=np.load(out/'physical_stage3_checkpoint.npz')
        common=dict(state=physical['state'],points=physical['points'],
            scan=dict(ranges_m=physical['ranges_m']),prediction=fork_data['initial_prediction'],
            global_time=fork_data['global_time_s'],rng=fork_data['random_state'],sequence=fork_data['sequence'])
        results=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            async def segment(mode,expected,global_start=0.,initial_prediction=None):
                ep=out/mode;(ep/'rgb').mkdir(parents=True,exist_ok=False);(ep/'lidar').mkdir()
                await reset(expected);command=expected[-2:].copy()
                agreement=initial_state_errors(measured_state(robot,0,command),expected)
                if not agreement['passed']:raise RuntimeError('Physical fork differs from common state')
                if mode=='approach':epoch=reset_reply['command_epoch']
                else:
                    reply=client.call(dict(op='restore',mode=mode));epoch=reply['epoch'];write(ep/'restore_reply.json',reply)
                    laser.random.bit_generator.state=copy.deepcopy(common['rng']);laser.sequence=common['sequence']
                executor=LeasedExecutor(cfg['execution'],epoch)
                states=[];observations=[];jobs=[];contacts=[];overlaps=[];frame=0
                stop_at=None;stop_reason=None;visible_count=0;fork=False
                def on_contacts(headers,data):
                    for h in headers:
                        pair=[str(capture['PhysicsSchemaTools'].intToSdfPath(x)) for x in (h.actor0,h.actor1)]
                        if any(x.startswith(worker.prefixes[0]+'/L1Air/') for x in pair) and any('/Kitchen/' in x and 'Kitchen_Ground' not in x for x in pair):contacts.append(pair)
                subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
                limit=120. if mode=='approach' else 16.
                stream=(ep/'observations.jsonl').open('w')
                try:
                    for step in range(int((limit+.7)*120)+1):
                        stamp=step/120;policy_time=global_start+stamp;state=measured_state(robot,step,command)
                        if states and np.linalg.norm(state[2:4]-states[-1][2:4])>.006:
                            raise RuntimeError('Infrastructure: articulation root jumped after reset')
                        if step%12==0:
                            rgb=await observe()
                            if step==0 and initial_prediction is not None:
                                prediction=copy.deepcopy(initial_prediction);points=common['points'];scan=common['scan']
                            else:
                                points,scan=laser.capture(robot,policy_time)
                                prediction=client.call(dict(op='step',time_s=policy_time),dict(rgb=rgb,lidar_points=points))
                            np.savez_compressed(ep/'lidar'/f'frame_{frame:06d}.npz',ranges_m=scan['ranges_m'],time_s=policy_time)
                            jobs.append(pool.submit(save_observation,ep,frame,rgb))
                            pixels,_=worker.read_visibility(worker.sensors[1],goal['name'])
                            visible_count=visible_count+1 if pixels>=25 else 0
                            o=dict(index=frame,time_s=stamp,policy_time_s=policy_time,rgb=f'rgb/frame_{frame:06d}.png',
                                policy_prediction=prediction,target_pixels_evaluation_only=int(pixels),
                                oracle_sent_to_policy=False,shared_entry_packet=bool(step==0 and initial_prediction is not None))
                            observations.append(o);stream.write(json.dumps(o,allow_nan=False)+'\n');stream.flush()
                            frame+=1
                            write(out/'status.json',dict(phase=mode,case=case['id'],time_s=stamp,
                                  completed_modes=len(results),wall_s=time.time()-began))
                            stage=prediction.get('controller_state',{}).get('task_stage',{}).get('index')
                            if mode=='approach' and stage==3 and not prediction.get('failure') and not prediction.get('terminal'):
                                common.update(state=state.copy(),prediction=copy.deepcopy(prediction),global_time=policy_time,
                                    points=points.copy(),scan=copy.deepcopy(scan),rng=copy.deepcopy(laser.random.bit_generator.state),sequence=laser.sequence)
                                write(out/'checkpoint_reply.json',client.call(dict(op='checkpoint')))
                                np.savez_compressed(out/'physical_stage3_checkpoint.npz',state=state,points=points,ranges_m=scan['ranges_m'])
                                fork=True;states.append(state);break
                            if stop_at is None and (prediction.get('terminal') or prediction.get('failure') or stamp>=limit):
                                stop_at=stamp;stop_reason=prediction.get('failure') or ('terminal' if prediction.get('terminal') else 'timeout')
                            if stop_at is not None:
                                prediction['command_vw']=[0.,0.];prediction['command_lease']['command_vw']=[0.,0.]
                            if not executor.lease.offer(prediction['command_lease'],policy_time):raise RuntimeError('Invalid command lease')
                        if step%4==0:
                            _,desired=executor.step(None,policy_time,command,float(np.linalg.norm(state[9:11])),float(state[14]))
                            command+=np.clip(desired-command,[-.02,-.05],[.02,.05])
                            overlaps.extend(worker.check_overlap(state[2:5],state[5:9]))
                        state[-2:]=command;states.append(state)
                        if contacts or overlaps:break
                        if stop_at is not None and stamp-stop_at>=.6-1e-8 and np.linalg.norm(state[9:11])<.02 and abs(state[14])<.05:break
                        v,w=command
                        robot.set_dof_velocity_targets([[(v-w*track/2)/radius,(v+w*track/2)/radius]],dof_indices=indices)
                        capture['SimulationManager'].step(update_fabric=True)
                finally:
                    stream.close();subscription=None
                    robot.set_dof_velocity_targets(np.zeros((1,2)),dof_indices=indices)
                for job in jobs:await asyncio.to_thread(job.result)
                states=np.asarray(states);np.savez_compressed(ep/'trajectory.npz',states=states)
                final=states[-1];safe=not contacts and not overlaps
                position=float(np.linalg.norm(final[2:4]-goal['goal_xy']));heading=abs(float(wrap(yaw(final[5:9])-goal['goal_yaw'])))
                result=dict(case_id=case['id'],mode=mode,stage3_reached=fork,terminal=stop_reason=='terminal',
                    failure=stop_reason if stop_reason!='terminal' else None,contacts=contacts,overlaps=sorted(set(overlaps)),
                    safe=bool(safe),settled=bool(np.linalg.norm(final[9:11])<.02 and abs(final[14])<.05),
                    target_visible=visible_count>=2,position_error_m=position,heading_error_rad=heading,
                    old_strict_success=bool(safe and stop_reason=='terminal' and position<=.08 and heading<=.12 and visible_count>=2),
                    duration_sim_s=float(final[1]),decision_stop_time_s=stop_at,frames=frame,initial_state_agreement=agreement,
                    oracle_used_for_control=False,goal_coordinates_sent_to_policy=False,automatic_retries=0,
                    hashes={n:sha256(ep/n) for n in ['trajectory.npz','observations.jsonl']})
                write(ep/'result.json',result);return result
            approach=dict(reused_original_stage12=True,source=case['parent_stage3_source'])
            for mode in manifest['stage3_protocol']['variants']:
                results.append(await segment(mode,common['state'],common['global_time'],common['prediction']))
            client.close();worker.timeline.pause();worker.timeline.commit()
            write(out/'result.json',dict(status='completed',case=case['id'],stage3_reached=bool(common),
                approach=approach,trials=results,wall_s=time.time()-began))
            write(out/'status.json',dict(phase='completed',completed_modes=len(results),stage3_reached=bool(common)))
    except BaseException:
        write(out/'error.json',dict(traceback=traceback.format_exc()));raise
