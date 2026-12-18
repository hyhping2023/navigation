"""Zero-command capability probe, not a navigation or real-time acceptance."""
import asyncio
import json
from pathlib import Path
import time
import traceback
import numpy as np
from .control_receiver import CameraReceiver
from .native_pump import NativeActuationPump,PhysicsStepClock,physx_step_clock,backend_step_clock
from .system import atomic_json


async def probe(out,robot,dofs,state,render,capture,simulation,physics_interface,physx_interface,scene_id):
    out=Path(out)
    class ZeroControl:
        snapshot=None;version=None
        applied=np.zeros(2)
        wheel_rates=staticmethod(CameraReceiver.wheel_rates)
        def tick(self,*args):return np.zeros(2)
        def stop(self):pass
    control=ZeroControl();intervals=[];error=None
    generic_clock=PhysicsStepClock(physics_interface.subscribe_physics_on_step_events)
    aggregate_physx=physx_step_clock(physx_interface)
    import omni.physics.core
    registry=omni.physics.core.get_physics_interface()
    backend_registry=[dict(id=int(i.id),name=registry.get_simulation_name(i),active=registry.is_simulation_active(i),
        counter=int(physics_interface.get_simulation_step_count(i)),timestamp=int(physics_interface.get_simulation_timestamp(i)),
        configured_scene_rate=int(physics_interface.get_simulation_time_steps_per_second(i,physics_interface.get_attached_stage(),scene_id)))
        for i in registry.get_simulation_ids()]
    atomic_json(out/'backend_clock_diagnosis.json',dict(registry=backend_registry,
        explicit_manual_dt=simulation.get_physics_dt(),main_scene_id=scene_id,attached_stage=physics_interface.get_attached_stage()))
    physics_clock=backend_step_clock(registry,physics_interface,scene_id,simulation.get_physics_dt)
    reported_before=simulation.get_simulation_time()
    pump=NativeActuationPump(control,state,lambda rates:robot.set_dof_velocity_targets([rates],dof_indices=dofs),
        lambda:simulation.step(steps=4,update_fabric=True),sim_clock=physics_clock)
    pump.start()
    try:
        for i in range(3):
            start=time.perf_counter();before=len(pump.rows)
            await asyncio.sleep(.55);pump.check()
            intervals.append(dict(kind='cooperative_wait',index=i,start_s=start,end_s=time.perf_counter(),
                actual_zero_write_calls=len(pump.rows)-before))
        for i in range(3):
            start=time.perf_counter();before=len(pump.rows)
            await render();color,depth=capture();pump.check()
            intervals.append(dict(kind='actual_RGBD_render',index=i,start_s=start,end_s=time.perf_counter(),
                actual_zero_write_calls=len(pump.rows)-before,depth_shape=list(depth.shape),rgb_shape=list(color.shape)))
            np.save(out/f'probe_depth_{i:02d}.npy',depth)
    except Exception:error=traceback.format_exc()
    finally:
        try:await pump.halt()
        except Exception:
            if error is None:error=traceback.format_exc()
    with (out/'native_writes.jsonl').open('w') as stream:
        for row in pump.rows:stream.write(json.dumps(row)+'\n')
    result=dict(scope='zero_command_engine_capability_only',error=error,intervals=intervals,
        physics_callback_steps=physics_clock.steps,physics_callback_time_s=physics_clock.seconds,
        generic_callback_steps=generic_clock.steps,generic_callback_time_s=generic_clock.seconds,
        aggregate_physx_steps=aggregate_physx.steps,aggregate_physx_time_s=aggregate_physx.seconds,
        selected_scene_id=scene_id,backend_registry=backend_registry,clock_kind='engine_backend_step_counter',
        measured_physics_min_dt=physics_clock.minimum_dt,measured_physics_max_dt=physics_clock.maximum_dt,
        manager_reported_time_delta_s=simulation.get_simulation_time()-reported_before,
        writes=len(pump.rows),all_requested_writes_zero=all(not any(r['applied_vw']) for r in pump.rows),
        zero_API_write_confirmed=pump.zero_write_confirmed,physics_steps=pump.steps,
        actual_render_interleaving=any(r['kind']=='actual_RGBD_render' and r['actual_zero_write_calls']>0 for r in intervals),
        synthetic_wait_meets_original_single_window=(len([r for r in intervals if r['kind']=='cooperative_wait'])==3 and all(r['actual_zero_write_calls']>=10 for r in intervals if r['kind']=='cooperative_wait')),
        native_navigation_executions=0,model_calls=0,physical_driver_connected=False,real_time_accepted=False)
    result['capability_passed']=bool(error is None and result['all_requested_writes_zero'] and result['actual_render_interleaving'])
    atomic_json(out/'native_capability_probe.json',result)
    physics_clock.close()
    generic_clock.close()
    aggregate_physx.close()
    atomic_json(out/'progress.json',dict(status='probe_complete',navigation=False,capability_passed=result['capability_passed']))
    return result


def diagnose_steps(out,robot,dofs,simulation,core_interface,physx_interface,stage):
    """Compare step counters with/without fabric; keep wheel requests zero."""
    from pxr import UsdPhysics
    core=PhysicsStepClock(core_interface.subscribe_physics_on_step_events)
    physical=physx_step_clock(physx_interface)
    scenes=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            scenes.append(dict(path=str(prim.GetPath()),steps_per_second=prim.GetAttribute('physxScene:timeStepsPerSecond').Get()))
    result=dict(scope='zero_command_step_diagnosis',scenes=scenes,
        configured_dt=simulation.get_physics_dt(),methods=[],native_navigation=0,model_calls=0,
        all_requested_commands_zero=True,real_time_accepted=False)
    for steps,fabric in [(1,False),(1,True),(4,False),(4,True)]:
        robot.set_dof_velocity_targets([[0.,0.]],dof_indices=dofs)
        before=(core.steps,core.seconds,physical.steps,physical.seconds,
                simulation.get_num_physics_steps(),simulation.get_simulation_time())
        simulation.step(steps=steps,update_fabric=fabric)
        after=(core.steps,core.seconds,physical.steps,physical.seconds,
               simulation.get_num_physics_steps(),simulation.get_simulation_time())
        result['methods'].append(dict(requested_steps=steps,update_fabric=fabric,
            core_callbacks=after[0]-before[0],core_time_s=after[1]-before[1],
            physx_callbacks=after[2]-before[2],physx_time_s=after[3]-before[3],
            manager_steps=after[4]-before[4],manager_time_s=after[5]-before[5]))
        atomic_json(Path(out)/'step_diagnosis.json',result)
    result.update(core_contexts=core.contexts,physx_min_dt=physical.minimum_dt,physx_max_dt=physical.maximum_dt,
        core_simulate_doc=getattr(core_interface.simulate,'__doc__',''),
        physx_simulate_doc=getattr(getattr(physx_interface,'simulate',None),'__doc__',''))
    core.close();physical.close()
    atomic_json(Path(out)/'step_diagnosis.json',result)
    atomic_json(Path(out)/'progress.json',dict(status='step_diagnosis_complete',navigation=False))
    return result
