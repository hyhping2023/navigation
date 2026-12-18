"""Search continuation, original-frame semantics and process-independent expiry."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import threading
import time
import numpy as np
import pytest
from PIL import Image
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.planner import Planner
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.semantic_async import AsyncSemantics,SemanticSource
from rgbd_v2.full_policy import DepthV2SystemPolicy
from rgbd_v2.system import SystemControl,NavigationWorkerClient
from rgbd_v2.swept_checker import SweptChecker
from test_depth_v2_geometry import world,execution,obstacle
from test_depth_v2_adapter import checker as body_fixture


PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_system_v1.json'


def packet(now=10.,sequence=1):
    return dict(epoch='task',clock_id='local_monotonic',observation_sequence=sequence,geometry_epoch=0,map_revision=1,
        observation_wall_monotonic_s=now,decision_wall_monotonic_s=now,observation_time_s=0.,valid_for_s=.2,
        command_vw=[.06,0.],receiver_applied_vw=[0.,0.],all_early_brakes_certified=True,stage=2,
        method_revision='rgbd-stage2-nav3d-v5',policy_revision='rgbd-stage2-nav3d-v5',lidar_used=False,oracle_used=False)


def test_search_resumes_the_frontier_after_a_per_call_expansion_limit():
    _,layers=world();planner=Planner(SweptChecker(layers,execution()),max_expansions=1,wall_budget_s=.5)
    first=planner.plan([0,0,0],[.3,.2,.4]);session=planner.session
    second=planner.plan([0,0,0],[.3,.2,.4])
    assert first['search_pending'] and second['resumed_same_snapshot']
    assert planner.session is session and second['total_expansions']>first['total_expansions']
    assert len(session['nodes'])>1


def test_search_session_is_not_reused_after_geometry_change():
    _,layers=world();planner=Planner(SweptChecker(layers,execution()),max_expansions=1)
    planner.plan([0,0,0],[.3,.2,.4]);old=planner.session
    layers.update(replace(layers.snapshot,version=replace(layers.snapshot.version,geometry=1)))
    result=planner.plan([0,0,0],[.3,.2,.4])
    assert planner.session is not old and not result['resumed_same_snapshot']


def test_far_obstacle_does_not_erase_a_certified_straight_prefix():
    _,layers=world();obstacle(layers,[.6,0,.15]);planner=Planner(SweptChecker(layers,execution()))
    result=planner.plan([-.6,0,0],[.8,0,0])
    assert not result['complete'] and result['commands'] and result['reason']=='certified_straight_prefix'
    assert result['path'][-1][0]>-.6 and result['path'][-1][0]<.6
    assert not result['motion_authority']


def test_speed_and_goal_tolerances_come_from_constructor():
    _,layers=world();planner=Planner(SweptChecker(layers,execution()),linear_speeds=(.03,),angular_rates=(0.,),turn_rate=.1,
                                  position_tolerance=.01,yaw_tolerance=.02)
    result=planner.plan([0,0,0],[.12,0,0]);assert result['complete']
    assert result['commands']==[[.03,0.]] and abs(result['durations_s'][0]-4.)<1e-8


def test_route_across_new_observation_is_only_a_proposal_until_current_rechecks():
    g,checker=body_fixture('full',0.);g.seen[:]=2;g.revision+=1
    adapter=RoutePlannerAdapter(g.config)
    first=adapter.route(checker,[0,0,0],[.3,0,0]);assert first['complete']
    g.revision+=1
    second=adapter.route(checker,[0,0,0],[.3,0,0])
    assert second['proposal_only'] and second['current_start_connector_certified']
    assert not second['complete'] and not second['route_certified'] and second['map_revision']==-1


@pytest.mark.parametrize('stall',[.5,1.,3.])
def test_driver_expires_commands_while_inference_is_stalled(stall):
    now=[10.];config=load_nav3d(PROFILE);control=SystemControl(config,'task',clock=lambda:now[0])
    assert control.offer(packet())
    moving=[]
    for tick in range(int(stall*30)+1):
        now[0]=10.+tick/30;moving.append(control.tick(0.,0.))
    assert any(np.any(c) for c in moving[:6]) and not moving[-1].any()
    assert control.diagnostics()['control_tick_count']>=16
    assert not control.offer(packet(10.,sequence=2))


def test_changed_actuator_state_rejects_a_certificate_for_an_old_state():
    now=[10.];control=SystemControl(load_nav3d(PROFILE),'task',clock=lambda:now[0])
    control.receiver.applied=np.array([.03,0.])
    assert not control.offer(packet()) and control.last_reason=='actuator_precondition_changed'


def test_late_control_wakeup_invalidates_live_lease_without_refreshing_capture():
    from rgbd_v2.control_process import expire_delayed_cycle
    now=[10.];control=SystemControl(load_nav3d(PROFILE),'task',clock=lambda:now[0])
    assert control.offer(packet())
    live=control.bridge.mailbox.packet
    # Normal jitter leaves the lease and its original capture time intact.
    assert expire_delayed_cycle(control,10.,10.001,-np.inf)==-np.inf
    assert control.bridge.mailbox.packet is live
    now[0]=10.5
    cutoff=expire_delayed_cycle(control,10.+1/30,now[0],-np.inf)
    assert cutoff==now[0] and live['observation_wall_monotonic_s']==10.
    assert control.bridge.mailbox.packet is None
    assert control.last_reason=='control_deadline_missed'
    assert np.allclose(control.tick(0.,0.),[0.,0.])
    # A later emergency cutoff must never move backwards after another delay.
    assert expire_delayed_cycle(control,10.,10.5,11.)==11.


def test_driver_rechecks_sample_age_after_a_blocking_command_read(monkeypatch,tmp_path):
    import rgbd_v2.control_process as module
    now=[10.];client=object.__new__(module.ControlProcessClient)
    client.ipc=tmp_path;client.config=load_nav3d(PROFILE);client.applied=np.zeros(2)
    client.feedback_sequence=0;client.ticks=[];feedback=[]
    monkeypatch.setattr(module.time,'perf_counter',lambda:now[0])
    monkeypatch.setattr(module,'atomic_json',lambda p,v:feedback.append(v))
    def delayed_read():
        now[0]+=.13
        return dict(wall_monotonic_s=10.,applied_vw=[.02,0.],driver_applied_precondition_vw=[0.,0.])
    client.read=delayed_read
    assert np.allclose(client.tick(0.,0.),[0.,0.])
    assert feedback[0]['time_s']==10. and client.ticks==[10.13]


def test_version_rollback_or_wrong_task_cancels_the_previous_packet():
    now=[10.];control=SystemControl(load_nav3d(PROFILE),'task',clock=lambda:now[0])
    assert control.offer(packet())
    assert not control.offer(dict(packet(sequence=2),geometry_epoch=0,map_revision=0))
    assert control.bridge.mailbox.packet is None


def test_asynchronous_masks_are_applied_to_original_frame_with_reexpressed_pose():
    old=SimpleNamespace(sequence=4,time_s=1.);current=SimpleNamespace(sequence=8,time_s=2.)
    source=SemanticSource(old,2,(.1,.2,.3),'board','task');calls=[]
    backend=SimpleNamespace(poll=lambda:[dict(source=source,detections=['old_mask'],surfaces=[],error=None)],submit=lambda x:None)
    fake=SimpleNamespace(async_semantics=backend,epoch='task',category='board',
        system={'semantic_max_source_age_s':2.},semantic_diagnostics=[],last_async_submission=2.,
        config={'perception':{'period_s':.5}},settings={'semantic_search':{'enabled':False}},
        odometry=SimpleNamespace(source_pose=lambda anchor,pose:[1.,2.,.3],anchor_id=3),
        grid=SimpleNamespace(geometry_epoch=1),target_bearings=SimpleNamespace(observe=lambda f,p,d:calls.append((f,p,d))),
        target=SimpleNamespace(update_native=lambda f,p,d:calls.append((f,p,d))))
    DepthV2SystemPolicy.update_semantics(fake,current,np.zeros(3))
    assert len(calls)==2 and all(c[0] is old and c[1].tolist()==[1.,2.,.3] for c in calls)
    assert fake.semantic_diagnostics[-1]['accepted'] and not fake.semantic_diagnostics[-1]['source_time_refreshed']
    fake.epoch='other';calls.clear();DepthV2SystemPolicy.update_semantics(fake,current,np.zeros(3))
    assert not calls and not fake.semantic_diagnostics[-1]['accepted']


def test_semantic_queue_drops_superseded_pending_images_without_blocking_control():
    entered=threading.Event();release=threading.Event();seen=[]
    class Detector:
        last_surfaces=[]
        def detect(self,frame,category):
            seen.append(frame.sequence);entered.set();release.wait(2.);return []
    backend=AsyncSemantics(Detector())
    def source(seq):return SemanticSource(SimpleNamespace(sequence=seq),0,(0,0,0),'board','task')
    try:
        backend.submit(source(0));assert entered.wait(1.)
        backend.submit(source(1));backend.submit(source(2));assert backend.inbox.qsize()==1 and backend.dropped==1
        release.set();deadline=time.monotonic()+2.
        while backend.completed<2 and time.monotonic()<deadline:time.sleep(.01)
        assert seen==[0,2]
    finally:release.set();backend.close()


def test_external_worker_preserves_capture_timestamp_and_has_no_driver_interface(tmp_path):
    config=load_nav3d(PROFILE);config['mapping']['extent_m']=2.
    for name in ('rgb','depth_f32'): (tmp_path/name).mkdir()
    Image.fromarray(np.zeros((720,1280,3),np.uint8)).save(tmp_path/'rgb/000000.png')
    np.save(tmp_path/'depth_f32/000000.npy',np.full((512,512),2.,np.float32))
    service=Path(__file__).resolve().parents[1]/'scripts/serve_depth_v2_system.py'
    client=NavigationWorkerClient(tmp_path/'system',config,'board',[sys.executable],service)
    try:
        deadline=time.monotonic()+20.
        while not (tmp_path/'system/ready.json').exists():
            client.poll();assert time.monotonic()<deadline;time.sleep(.02)
        captured=time.perf_counter();client.submit(0,0.,captured,[0.,0.]);result=None
        while result is None:
            result=client.poll();assert time.monotonic()<deadline;time.sleep(.02)
        assert result['observation_wall_monotonic_s']==captured
        assert result['policy_ingress_wall_monotonic_s']>=captured
        assert result['system_revision']=='rgbd-v2-system-dev-v1' and result['command_vw']==[0.,0.]
    finally:client.close()
    assert (tmp_path/'system/completion.json').exists()


def test_control_process_ticks_and_expires_during_a_blocked_driver(tmp_path):
    import asyncio
    from rgbd_v2.control_process import ControlProcessClient
    from rgbd_v2.system import clock_domain
    config=load_nav3d(PROFILE)
    service=Path(__file__).resolve().parents[1]/'scripts/serve_depth_v2_control.py'
    client=ControlProcessClient(tmp_path/'actuator',config,'task',[sys.executable],service)
    try:
        deadline=time.perf_counter()+15.
        while not client.ready:
            assert time.perf_counter()<deadline;time.sleep(.02)
        client.tick(0.,0.);time.sleep(.04)
        # Refresh feedback after the readiness wait. A descheduled test driver
        # must not offer a fresh lease with already stale actuator feedback.
        client.tick(0.,0.)
        receipt=asyncio.run(client.offer_async(dict(packet(time.perf_counter()),source_clock_domain=clock_domain())))
        assert receipt['accepted'],receipt
        first=client.tick(0.,0.)
        assert first[0]>0 and first[0]<=config['execution']['max_command_delta_per_control'][0]
        start=time.perf_counter();time.sleep(.55)
        end=time.perf_counter();last=client.tick(0.,0.)
        rows=[json.loads(line) for line in (client.ipc/'ticks.jsonl').read_text().splitlines()]
        independent=[r for r in rows if start<r['wall_monotonic_s']<end]
        assert len(independent)>=10 and not independent[-1]['lease_active']
        assert np.allclose(last,[0.,0.])
        assert client.diagnostics()['driver_update_interval_p99_ms']>400.
        assert client.diagnostics()['control_interval_p99_ms']<150.
        # No delivery acknowledgements arrived during the pause: the process
        # must not invent a fully ramped .06 m/s actuator state.
        assert max(r['applied_vw'][0] for r in rows)<=.04+1e-9
    finally:client.close()
    assert json.loads((client.folder/'completion.json').read_text())['final_applied_vw']==[0.,0.]
    assert (client.folder/'ticks.jsonl').exists() and not client.ipc.exists()


def test_control_process_rejects_foreign_capture_clock_and_old_emergency_source(tmp_path):
    import asyncio
    from rgbd_v2.control_process import ControlProcessClient
    from rgbd_v2.system import clock_domain
    client=ControlProcessClient(tmp_path/'actuator',load_nav3d(PROFILE),'task',[sys.executable],
        Path(__file__).resolve().parents[1]/'scripts/serve_depth_v2_control.py')
    try:
        deadline=time.perf_counter()+15.
        while not client.ready:
            assert time.perf_counter()<deadline;time.sleep(.02)
        client.tick(0.,0.);time.sleep(.04)
        receipt=asyncio.run(client.offer_async(dict(packet(time.perf_counter()),source_clock_domain={'host':'foreign'})))
        assert not receipt['accepted'] and receipt['reason']=='foreign_source_clock_domain'
        captured=time.perf_counter();client.stop();time.sleep(.04)
        receipt=asyncio.run(client.offer_async(dict(packet(captured,2),source_clock_domain=clock_domain())))
        assert not receipt['accepted'] and receipt['reason']=='source_precedes_emergency_stop'
    finally:client.close()


def test_user_nominal_20mm_geometry_keeps_base_top_xy_and_all_axis_margin():
    profile=PROFILE.with_name('femto_depth_v2_system_20mm_v1.json')
    old=load_nav3d(PROFILE);current=load_nav3d(profile)
    a=old['robot']['collision_boxes_base'][0];b=current['robot']['collision_boxes_base'][0]
    assert b['center'][:2]==a['center'][:2] and b['size'][:2]==a['size'][:2]
    assert b['center'][2]-b['size'][2]/2==pytest.approx(.02)
    assert b['center'][2]+b['size'][2]/2==pytest.approx(a['center'][2]+a['size'][2]/2)
    assert current['robot']['collision_boxes_base'][1:]==old['robot']['collision_boxes_base'][1:]
    assert current['robot']['obstacle_margin_m']==.04 and current['mapping']['z_min_m']==-.05
    assert current['development']['stage2_navigation']['start_prior_z_bounds_m']==[.05,1.15]
    # Loading the opt-in geometry never mutates the legacy configuration.
    assert load_nav3d(PROFILE)['robot']['collision_boxes_base']==old['robot']['collision_boxes_base']


def test_20mm_entity_with_40mm_margin_is_rejected_even_with_complete_storage():
    from rgbd_v2.validation import geometry_preflight
    config=load_nav3d(PROFILE.with_name('femto_depth_v2_system_20mm_v1.json'))
    result=geometry_preflight(config)
    assert result['full_body']['full_padded_volume_covered']
    assert result['minimum_padded_body_z_m']==pytest.approx(-.02)
    assert result['nominal_floor_intersects_padded_body'] and not result['passed']
    assert not result['ground_contact_exemption_implemented'] and not result['missing_volume_filled']
    assert result['nominal_base_geometry']['measurement_verified'] is False


@pytest.mark.parametrize('accepted',[False,True])
def test_rejected_batch_stops_at_first_failure_but_success_checks_every_pose(accepted):
    from rgbd_v2.lease_verification import FailFastHorizonChecker
    calls=[]
    checker=SimpleNamespace(grid=None,assess=lambda pose,**kw:(calls.append(kw) or dict(valid=accepted,reason='fixture')))
    wrapped=FailFastHorizonChecker(checker,10.,.02)
    result=wrapped.batch_poses(np.zeros((6,3)))
    assert len(calls)==(6 if accepted else 1)
    assert bool(result.all())==accepted
    assert all(c==dict(evaluation_time_s=10.,evaluation_budget_m=.02) for c in calls)


def test_fail_fast_native_path_still_certifies_all_branches_for_a_free_fixture():
    g,checker=body_fixture('full',0.);g.seen[:]=2;g.revision+=1
    baseline=checker.certify_native_lease([0.,0.,0.],[0.,0.],[.06,.1])
    checker.v2['fail_fast_native_certification']=True
    current=checker.certify_native_lease([0.,0.,0.],[0.,0.],[.06,.1])
    assert baseline and current
