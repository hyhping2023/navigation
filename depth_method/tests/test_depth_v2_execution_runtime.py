"""Exact map/recording behavior and engine-thread actuator ownership."""
import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import sys
import threading
import numpy as np
import pytest
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.full_height_map import FullHeightMap
from rgbd_v2.native_pump import NativeActuationPump
from rgbd_v2.execution_packet import execution_packet
from rgbd_v2.system import SystemControl
from rgbd_v2.archive_queue import BoundedArchive,ArchiveBackpressure
from test_depth_v2_ray_cuboid import config
from test_depth_v2_full_height import floor_and_wall,frame
from test_depth_v2_system import packet,PROFILE


ROOT=Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('workers',[2,4])
def test_parallel_history_matches_serial_evidence_and_source_times(workers):
    c=config();c['development']['stage2_navigation']['depth_v2']['full_height_map']['compiled_depth_projection']=True
    fast=deepcopy(c);fast['development']['stage2_navigation']['depth_v2']['full_height_map']['history_projection_workers']=workers
    graph=SimpleNamespace(correction_revision=0,anchor_id=0,delta=np.zeros(3))
    graph.source_pose=lambda anchor,p:np.asarray(p)+graph.delta
    serial=FullHeightMap(c,graph);parallel=FullHeightMap(fast,graph)
    for q in range(6):
        if q in (2,4):graph.correction_revision+=1;graph.delta+=np.array([.07,-.03,.025])
        f=frame(floor_and_wall(c),q+1.,q);pose=np.array([q*.01,0.,0.])+graph.delta
        serial.integrate(f,pose);parallel.integrate(f,pose)
        for name in ['free_at','height_free_at','occupied','hit_at','hit_z']:
            assert np.array_equal(getattr(serial,name),getattr(parallel,name),equal_nan=True)
        assert serial.pose_budget==parallel.pose_budget and serial.geometry_epoch==parallel.geometry_epoch
        assert [(s.sequence,s.time_s) for s in serial.sources]==[(s.sequence,s.time_s) for s in parallel.sources]
        if parallel.history_projection_diagnostics:
            assert parallel.history_projection_diagnostics['peak_in_flight']<=2*workers


@pytest.mark.parametrize('workers',[0,3,8,True,1.5])
def test_parallel_history_capacity_is_explicit_and_bounded(workers):
    c=config();c['development']['stage2_navigation']['depth_v2']['full_height_map'].update(compiled_depth_projection=True,history_projection_workers=workers)
    with pytest.raises(ValueError):FullHeightMap(c)


def native_fixture():
    c=load_nav3d(ROOT/'depth_method/config/femto_depth_v2_runtime_execution_v2.json')
    rgb=np.zeros((720,1280,3),np.uint8);depth=np.full((512,512),1.6,np.float32)
    return c,NativeFrame(rgb,depth,1.,1.,1.,1)


def test_projection_cache_preserves_all_pixels_and_rejects_changed_input():
    c,f=native_fixture();old=deepcopy(c)
    old['development']['stage2_navigation']['depth_v2']['runtime_execution']['cache_native_projection']=False
    a,b=NativeAdapter(old),NativeAdapter(c)
    expected=a.project(f);actual=b.project(f);again=b.project(f)
    assert all(np.array_equal(x,y,equal_nan=True) for x,y in zip(expected,actual))
    assert actual is again and b.projection_cache_hits==1
    assert all(not x.flags.writeable for x in actual)
    f.depth_m[200,200]=.6
    changed=b.project(f);assert changed is not again
    assert all(np.array_equal(x,y,equal_nan=True) for x,y in zip(a.project(f),changed))
    b.self_depth[:]=f.depth_m
    changed2=b.project(f);assert changed2 is not changed
    for sequence in (2,3,4):b.project(NativeFrame(f.rgb,f.depth_m,sequence,sequence,sequence,sequence))
    assert len(b._projection_cache)==2


def test_projection_cache_never_bypasses_original_frame_validation():
    c,f=native_fixture();adapter=NativeAdapter(c);adapter.project(f)
    bad=NativeFrame(f.rgb.astype(np.float32),f.depth_m,1.,1.,1.,1)
    with pytest.raises(ValueError):adapter.project(bad)
    bad=NativeFrame(f.rgb,f.depth_m,1.,100.,1.,1)
    with pytest.raises(ValueError):adapter.project(bad)


@pytest.mark.parametrize('mutate',[None,'epoch','geometry','brakes','source_time'])
def test_compact_execution_packet_keeps_original_admission_and_ramp(mutate):
    c=load_nav3d(PROFILE);clock=[10.];a=SystemControl(c,'task',clock=lambda:clock[0]);b=SystemControl(c,'task',clock=lambda:clock[0])
    value=packet();value['large_diagnostic']='unused'*10000
    if mutate=='epoch':value['epoch']='other'
    if mutate=='geometry':value['map_revision']='bad'
    if mutate=='brakes':value['all_early_brakes_certified']=False
    if mutate=='source_time':value['observation_wall_monotonic_s']=8.
    compact=execution_packet(value)
    assert 'large_diagnostic' not in compact
    assert a.offer(value)==b.offer(compact)
    for i in range(12):
        clock[0]=10.+i/30
        assert np.array_equal(a.tick(0.,0.),b.tick(0.,0.))
    assert a.bridge.mailbox.packet is None and b.bridge.mailbox.packet is None


class ZeroControl:
    snapshot=None;version=None
    def __init__(self):self.stops=0;self.applied=np.zeros(2)
    def tick(self,*args):return np.zeros(2)
    def stop(self):self.stops+=1
    wheel_rates=staticmethod(lambda x:np.asarray(x))


def pump_fixture(clock=None):
    control=ZeroControl();writes=[];physical=[0.]
    def state():return np.zeros(3),np.array([1,0,0,0]),0.,np.zeros(3),np.zeros(3)
    def step():physical[0]+=1/30
    options={} if clock is None else dict(clock=lambda:clock[0])
    pump=NativeActuationPump(control,state,lambda x:writes.append(np.asarray(x).copy()),step,sim_clock=lambda:physical[0],**options)
    return pump,control,writes,physical


def test_native_pump_never_calls_engine_objects_from_background_thread():
    pump,control,writes,physical=pump_fixture()
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(pump.tick)
        with pytest.raises(RuntimeError,match='engine thread'):future.result()
    assert writes==[] and physical[0]==0.


def test_native_pump_rejects_unowned_or_wrong_duration_physics():
    pump,control,writes,physical=pump_fixture();physical[0]=.1
    with pytest.raises(RuntimeError,match='outside'):pump.tick()
    assert not writes


def test_physics_callback_clock_tracks_real_steps_and_rejects_invalid_time():
    from rgbd_v2.native_pump import PhysicsStepClock
    arguments={}
    def subscribe(**kwargs):arguments.update(kwargs);return object()
    clock=PhysicsStepClock(subscribe)
    for _ in range(4):arguments['on_update'](1/120,None)
    assert clock()==pytest.approx(1/30) and clock.steps==4
    assert arguments['pre_step'] is False
    arguments['on_update'](np.nan,None)
    with pytest.raises(RuntimeError):clock()
    clock.close();assert clock.subscription is None


def test_scene_clock_does_not_double_count_the_fridge_asset_scene():
    from rgbd_v2.native_pump import PhysicsStepClock
    arguments={}
    clock=PhysicsStepClock(lambda **kwargs:arguments.update(kwargs),scene_id=7,require_lockstep=True)
    for _ in range(4):
        arguments['on_update'](1/120,SimpleNamespace(scene_path=3))
        arguments['on_update'](1/120,SimpleNamespace(scene_path=7))
    assert clock()==pytest.approx(1/30) and clock.steps==4
    arguments['on_update'](1/120,SimpleNamespace(scene_path=3))
    with pytest.raises(RuntimeError,match='lockstep'):clock()


def test_backend_counter_clock_rejects_reset_and_rate_change():
    from rgbd_v2.native_pump import BackendStepClock,backend_step_clock
    counter=[100];rate=[120]
    interface=SimpleNamespace(get_simulation_step_count=lambda i:counter[0],get_attached_stage=lambda:12,
        get_simulation_time_steps_per_second=lambda i,stage,scene:rate[0])
    clock=BackendStepClock(interface,3,7,lambda:1/rate[0]);counter[0]+=4
    assert clock()==pytest.approx(1/30) and clock.steps==4
    rate[0]=60
    with pytest.raises(RuntimeError,match='120Hz'):clock()
    rate[0]=120;counter[0]=0
    with pytest.raises(RuntimeError,match='reset'):clock()
    registry=SimpleNamespace(get_simulation_ids=lambda:[3,4],is_simulation_active=lambda i:True,
        get_simulation_name=lambda i:'PhysX')
    with pytest.raises(RuntimeError,match='Exactly one'):backend_step_clock(registry,interface,7,lambda:1/120)


def test_cooperative_runtime_requires_hot_transport_and_preserves_acceptance_flags():
    from rgbd_v2.configuration import apply_runtime_contract
    c=load_nav3d(ROOT/'depth_method/config/femto_depth_v2_runtime_execution_v2.json')
    v=c['development']['stage2_navigation']['depth_v2']
    v['system']['hot_frame_transport']=False
    with pytest.raises(ValueError,match='Explicit bounded'):apply_runtime_contract(c)
    v['system']['hot_frame_transport']=True;v['runtime_execution']['real_time_accepted']=True
    with pytest.raises(ValueError,match='Explicit bounded'):apply_runtime_contract(c)


def test_native_pump_delayed_writer_invalidates_old_source_before_recovery():
    clock=[10.];pump,control,writes,physical=pump_fixture(clock)
    pump.tick();clock[0]+=.13;pump.tick()
    assert control.stops==1 and len(writes)==2
    assert pump.rows[0]['sim_time_s']==0. and pump.rows[1]['sim_time_s']==1/30


def test_native_pump_keeps_writing_during_cooperative_capture_wait():
    async def scenario():
        pump,control,writes,physical=pump_fixture();third=asyncio.Event()
        pump.observe=lambda row,state:third.set() if len(pump.rows)>=3 else True
        pump.start()
        # Completion depends on three actual writes, not a favorable sleep.
        await asyncio.wait_for(third.wait(),5.)
        await pump.halt()
        assert len(pump.rows)>=3 and pump.zero_write_confirmed and not pump.running
        assert all(not r.any() for r in writes)
    asyncio.run(scenario())


def test_bounded_archive_preserves_order_and_exposes_backpressure():
    entered=threading.Event();release=threading.Event();seen=[];archive=BoundedArchive(1)
    def blocked():entered.set();release.wait(5.);seen.append(1)
    try:
        archive.submit(blocked);assert entered.wait(2.)
        with pytest.raises(ArchiveBackpressure):archive.submit(lambda:seen.append(2))
        assert archive.diagnostics()['records_silently_dropped']==0
    finally:release.set();archive.close()
    assert seen==[1] and archive.completed==1


def snapshot_policy():
    grid=SimpleNamespace(time=1.,p={'free_age_s':10.},free_at=np.ones((4,4,1)),occupied=np.zeros((4,4,1),bool),
        origin=np.zeros(2),resolution=.05,z=np.array([.5]),geometry_epoch=2,revision=3,
        settings={'free_rule':'measured_ray_crosses_column_endpoint_outside_column'},ray_rule=True)
    grid.layers=lambda:(np.ones((4,4),bool),np.zeros((4,4),bool))
    target=SimpleNamespace(fix={'center':np.ones(3),'surface':np.zeros(3),'normal':np.ones(2),'time_s':1.},confirmed=lambda t:True,goal=lambda:np.array([.1,.2,.3]))
    return SimpleNamespace(grid=grid,target=target,category='sink',checker=SimpleNamespace(anchor=np.zeros(3),mode='full_height_single_map'),
        odometry=SimpleNamespace(pose=np.zeros(3),diagnostics=lambda:{'correction_revision':1}),
        goal_assessment={'status':'certified_endpoint','goal_se2':[.1,.2,.3]},
        route={'complete':True,'map_revision':3,'path':[[0,0,0],[.1,.2,.3]]},route_goal=np.array([.1,.2,.3]),
        docking_candidates=SimpleNamespace(last={'status':'measured'}),blocker=None,settings={'revision':'rgbd-v2-staged-recovery-dev-v18'})


def test_single_pass_snapshot_equals_original_and_detaches_mutable_state(tmp_path):
    from femto_dev.stage2_nav3d_recording import save_map_snapshot,snapshot_arrays
    p=ROOT/'depth_method/tests/frozen_nav3d_recording_v1.py'
    spec=importlib.util.spec_from_file_location('femto_dev.frozen_runtime_recording',p)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    policy=snapshot_policy();old.save_map_snapshot(policy,tmp_path/'old.npz',1);save_map_snapshot(policy,tmp_path/'new.npz',1)
    with np.load(tmp_path/'old.npz') as a,np.load(tmp_path/'new.npz') as b:
        assert set(a.files)==set(b.files)
        for name in a.files:
            if a[name].dtype.kind in 'fc':assert np.array_equal(a[name],b[name],equal_nan=True),name
            else:assert np.array_equal(a[name],b[name]),name
    detached=snapshot_arrays(policy,1);policy.grid.origin[:]=5.;policy.target.fix['center'][:]=6.
    assert not detached['origin'].any() and (detached['target_center']==1.).all()


def test_worker_bootstrap_retains_original_lease_ramps_and_integration():
    from rgbd_v2.worker_bootstrap import lease_module
    from rgbnav.motion_lease import discrete_motion_commands
    from rgbnav.curvature_map import advance
    isolated=lease_module(ROOT);rng=np.random.default_rng(17)
    c=load_nav3d(PROFILE)['execution']
    for _ in range(30):
        old=rng.uniform(-.1,.1,2);desired=rng.uniform(-.1,.1,2);duration=float(rng.uniform(0.,.2))
        assert np.array_equal(discrete_motion_commands(c,old,desired,duration),isolated.discrete_motion_commands(c,old,desired,duration))
        pose=rng.uniform(-2.,2.,3)
        assert np.array_equal(advance(pose,desired,duration),isolated.advance(pose,desired,duration))


def test_execution_relay_preserves_source_and_does_not_wait_for_report():
    from rgbd_v2.execution_packet import ExecutionRelay
    source=packet();waiting=[source];sent=[]
    worker=SimpleNamespace(poll_execution=lambda:waiting.pop() if waiting else None)
    control=SimpleNamespace(snapshot=None,offer_nowait=lambda p:sent.append(p) or {'accepted':None})
    relay=ExecutionRelay(worker);relay.tick(control)
    assert sent==[source] and source['observation_wall_monotonic_s']==10.
    control.snapshot=dict(offer_sequence=1,offer_accepted=True,offer_reason='current_command',offer_wall_s=10.01,applied_vw=[.02,0.])
    relay.tick(control);assert relay.receipt(1)['admission_wall_s']==10.01


@pytest.mark.parametrize('lease_ok,stage,expired',[(True,2,False),(False,2,False),(True,1,True)])
def test_early_execution_is_after_lease_and_task_budget_gates(lease_ok,stage,expired):
    from femto_dev.stage2_nav3d import Nav3DPolicy
    from rgbdnav.odometry import Tracking
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=2.
    policy=Nav3DPolicy(c,'board');policy.stage=stage
    if expired:policy.started=-100.
    policy.odometry.step=lambda f:Tracking(np.zeros(3),True,100,'measured',0.)
    policy.grid.integrate=lambda *a:None
    policy.target.current_support.update=lambda *a:None
    policy._travel=lambda *a:np.array([.06,0.])
    policy._startup=lambda *a:np.array([0.,.2])
    policy._guard_current_support_range=lambda f,p,command:command
    policy._guard_current_frame_view=lambda f,p,command:command
    policy._record_semantic_heading_certificate=lambda *a:None
    policy.checker.diagnostic=lambda:{}
    phases=[];emitted=[]
    policy._lease_safe=lambda *a:phases.append('lease') or lease_ok
    policy.execution_sink=lambda p:(phases.append('execution'),emitted.append(p))
    policy._packet_goal_assessment=lambda *a:phases.append('diagnostic') or {'status':'not_requested'}
    _,native=native_fixture()
    result=policy.step_native(native,[0.,0.])
    assert phases.index('lease')<phases.index('execution')<phases.index('diagnostic')
    assert emitted[0]['command_vw']==result['command_vw']
    assert emitted[0]['all_early_brakes_certified']==bool(lease_ok and not expired)
    if not lease_ok or expired:assert emitted[0]['command_vw']==[0.,0.]
