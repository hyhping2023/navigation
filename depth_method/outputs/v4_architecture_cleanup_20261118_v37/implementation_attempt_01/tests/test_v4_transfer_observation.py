"""Checkpoint observation must precede any next-target front-based staging."""
import ast
import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.transfer_observation_policy import TransferObservationPolicy
from rgbd_v4.transfer_observation_config import PROFILE, SETTINGS
from rgbd_v4.direct_faucet_config import PROFILE as OLD_PROFILE, SETTINGS as OLD_SETTINGS
from test_v4_direct_faucet import track_input, pair


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.transfer_observation_policy as module
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v27.json')


@pytest.fixture
def policy(config):
    p=TransferObservationPolicy(config,'board')
    yield p
    p.shutdown()


def source_at(p,center):
    p.transfer_source=dict(anchor=0,pose=np.zeros(3),point=np.array(center),sequence=10,time_s=1.)
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,q:np.asarray(q))
    p.transfer_required=True;p.transfer_state='locate'


def frame(t=2.,sequence=20):return SimpleNamespace(time_s=t,sequence=sequence)


def test_only_one_requested_numeric_setting(config):
    assert dict(PROFILE,revision=OLD_PROFILE['revision'])==OLD_PROFILE
    assert {k:v for k,v in SETTINGS.items() if k not in OLD_SETTINGS}=={'transfer_observation_radius_m':1.5}
    assert all(SETTINGS[k]==v for k,v in OLD_SETTINGS.items())


def test_first_goal_unchanged_and_next_goal_requires_checkpoint(policy):
    assert policy.leg==0 and not policy.transfer_required
    policy.reset_goal_observation('sink')
    assert policy.leg==1 and policy.transfer_required and policy.transfer_state=='locate'


def test_map_and_localization_survive_goal_reset(policy):
    grid,odom=policy.grid,policy.odometry
    policy.reset_goal_observation('sink')
    assert policy.grid is grid and policy.odometry is odom


@pytest.mark.parametrize('distance',[.9,1.3,1.5])
def test_already_inside_disk_faces_in_place(policy,distance):
    source_at(policy,[distance,0.,.9])
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda q:True,
        plan=lambda *a:pytest.fail('No forced retreat or route when already inside'))
    assert policy._select_transfer_observation(frame(),np.zeros(3))
    assert policy.transfer_state=='face' and policy.transit_path is None
    np.testing.assert_allclose(policy._transfer_point(),[0.,0.])


def test_outside_disk_selects_reserved_route_and_ignores_front(policy):
    source_at(policy,[3.,0.,.9]);calls=[]
    policy.edge=SimpleNamespace(current=lambda:pytest.fail('Coarse transfer cannot ask for a front'))
    def plan(start,q):calls.append(q.copy());return np.array([start[:2],q])
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda q:True,plan=plan)
    assert policy._select_transfer_observation(frame(),np.zeros(3))
    point=policy._transfer_point()
    assert 1.45<np.linalg.norm(point-[3.,0.])<1.5
    assert len(calls)==1 and policy.transit_role=='target'


def test_blocked_closest_candidate_uses_another_reachable_pose(policy):
    source_at(policy,[3.,0.,.9]);attempts=[]
    def clear(q):return abs(q[1])>.05
    def plan(start,q):attempts.append(q.copy());return np.array([start[:2],q])
    policy._planning_circle=lambda:SimpleNamespace(clear=clear,plan=plan)
    assert policy._select_transfer_observation(frame(),np.zeros(3))
    assert abs(policy._transfer_point()[1])>.05
    assert policy.transfer_candidates[0]['circle_clear'] is False


def test_all_blocked_cannot_authorize_observation_pose(policy):
    source_at(policy,[3.,0.,.9])
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda q:False,
        plan=lambda *a:pytest.fail('Blocked positions cannot be planned'))
    assert not policy._select_transfer_observation(frame(),np.zeros(3))
    assert policy.transfer_destination is None


def test_source_and_observation_position_follow_map_correction(policy):
    source_at(policy,[3.,0.,.9])
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda q:True,plan=lambda a,b:np.array([a[:2],b]))
    assert policy._select_transfer_observation(frame(),np.zeros(3))
    before=policy._transfer_point().copy()
    policy.odometry.source_pose=lambda a,q:np.asarray(q)+[.2,.1,0.]
    np.testing.assert_allclose(policy._transfer_point(),before+[.2,.1])
    np.testing.assert_allclose(policy._transfer_center(),[3.2,.1,.9])


def test_new_detections_do_not_move_committed_coarse_target(policy):
    source_at(policy,[3.,0.,.9])
    policy.target.source=dict(point=np.array([3.02,.01,.9]))
    np.testing.assert_allclose(policy._transfer_center(),[3.,0.,.9])


def test_rgb_without_metric_target_keeps_original_exploration(policy):
    policy.reset_goal_observation('sink')
    assert policy.target.fix is None
    assert policy._transfer_travel(frame(),np.zeros(3),True) is None
    assert policy.transfer_source is None and policy.recovery.attempts==0


def test_facing_turn_uses_native_gate(policy):
    source_at(policy,[0.,1.,.9]);policy.transfer_state='face'
    policy.grid=SimpleNamespace(request_focus=lambda *a:None)
    policy._waiting_for_pivot_reference=lambda c:False
    checked=[]
    policy._gate=lambda pose,command:checked.append(command.copy()) or True
    result=policy._transfer_travel(frame(),np.zeros(3),True)
    assert result[0]==0 and result[1]>0 and len(checked)==1
    assert policy.recovery.attempts==0 and policy.recovery.active is None


def test_rejected_facing_turn_cannot_execute(policy):
    source_at(policy,[0.,1.,.9]);policy.transfer_state='face'
    policy.grid=SimpleNamespace(request_focus=lambda *a:None)
    policy._waiting_for_pivot_reference=lambda c:False;policy._gate=lambda *a:False
    failures=[]
    policy._transit_stop_replan=lambda reason:failures.append(reason) or np.zeros(2)
    assert not policy._transfer_travel(frame(),np.zeros(3),True).any()
    assert failures==['v27_transfer_facing_motion_rejected']


def test_facing_requires_real_stop_before_checkpoint(policy):
    source_at(policy,[1.,0.,.9]);policy.transfer_state='face'
    policy.grid=SimpleNamespace(request_focus=lambda *a:None)
    policy.current_applied=np.array([0.,.1])
    assert not policy._transfer_travel(frame(),np.zeros(3),False).any()
    assert policy.transfer_state=='face' and policy.transfer_observe_since is None


def test_checkpoint_clears_old_front_without_charging_recovery(policy):
    source_at(policy,[1.,0.,.9]);policy.current_applied=np.zeros(2)
    policy.edge=object();policy.local_edge.reference=object()
    policy._start_transfer_observation(frame(),np.zeros(3))
    assert policy.edge.current() is None and policy.local_edge.reference is None
    assert policy.transfer_state=='observe' and policy.transfer_observe_since==2.
    assert policy.recovery.attempts==0 and policy.recovery.active is None


def test_checkpoint_rebuilds_even_below_old_four_centimeter_threshold(config,policy):
    track,f,mask=track_input(config);pair(track,f,mask)
    policy.target=track;policy.odometry=track.odometry
    policy.transfer_source=copy.deepcopy(track.source);policy.transfer_required=True
    policy._start_transfer_observation(frame(3.,30),np.zeros(3))
    # The same target point still needs an independent new stopped pair.
    pair(track,f,mask,40,3.1)
    policy.local_edge.observe=lambda *a:None
    policy._update_transfer_observation(frame(3.6,45),np.zeros(3),True)
    assert policy.transfer_state=='front'
    event=policy.transfer_events[-1]
    assert event['event']=='near_target_geometry_rebuilt' and event['center_step_m']<.04
    assert event['confirmation_sequences']==[40,45]
    assert policy.target.region['sequence']==45


@pytest.mark.parametrize('stopped',[False,True])
def test_old_pair_cannot_complete_checkpoint(config,policy,stopped):
    track,f,mask=track_input(config);pair(track,f,mask)
    policy.target=track;policy.odometry=track.odometry
    policy.transfer_source=copy.deepcopy(track.source);policy.transfer_required=True
    policy._start_transfer_observation(frame(3.,30),np.zeros(3))
    policy._update_transfer_observation(frame(3.1,31),np.zeros(3),stopped)
    assert policy.transfer_state=='observe' and policy.transfer_required
    assert not any(e['event']=='near_target_geometry_rebuilt' for e in policy.transfer_events)


def test_stale_front_cannot_complete_checkpoint(policy):
    source_at(policy,[1.,0.,.9]);policy.transfer_state='front';policy.transfer_observe_since=2.
    policy.local_edge=SimpleNamespace(observe=lambda *a:None,ready=lambda t:True,
        reference=SimpleNamespace(current=lambda:dict(time_s=1.5)))
    policy._update_transfer_observation(frame(2.5,25),np.zeros(3),True)
    assert policy.transfer_required and policy.transfer_state=='front'


def test_checkpoint_timeout_enters_original_recovery(policy):
    source_at(policy,[1.,0.,.9]);policy.transfer_state='observe'
    policy.transfer_started_s=2.;policy.transfer_observe_since=2.
    policy.grid=SimpleNamespace(request_focus=lambda *a:None)
    failures=[];policy._transit_stop_replan=lambda r:failures.append(r) or np.zeros(2)
    policy._transfer_travel(frame(27.,270),np.zeros(3),True)
    assert failures==['v27_transfer_current_observation_unavailable']
    assert policy.recovery.attempts==0


def test_core_motion_methods_identical_to_v26():
    import rgbd_v4.transfer_observation_policy as new
    import rgbd_v4.direct_faucet_policy as old
    def methods(text):
        cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef))
        return {n.name:ast.dump(n) for n in cls.body if isinstance(n,ast.FunctionDef)}
    a=methods(Path(new.__file__).read_text());b=methods(Path(old.__file__).read_text().replace('v26','v27'))
    for name in ('_lease_safe','_reverse_command_allowed','_align','_select_body_recovery',
        '_body_continuation','_execute_action','_transit_command','_orient_staging'):
        assert a[name]==b[name],name


def test_native_factory_uses_new_policy():
    import rgbd_v4.transfer_observation_policy as module
    path=Path(module.__file__).parents[1]/'scripts/run_femto_nav3d_native.py'
    tree=ast.parse(path.read_text())
    matches=[n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)==
        "config['development']['stage2_navigation']['revision'] == 'rgbd-v4-target-centered-dev-v27'"]
    assert len(matches)==1
    body=ast.Module(body=copy.deepcopy(matches[0].body),type_ignores=[]);namespace={}
    exec(compile(ast.fix_missing_locations(body),'<native-factory>','exec'),namespace)
    assert namespace['FemtoPolicy'] is TransferObservationPolicy
