"""Clipping can rank a bounded view, but cannot create a target or free map."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.operable import OperablePolicy
from rgbd_v4.clipped_view import lateral_view_shift
import rgbd_v4.clipped_view as module


def proposal(side='right',limit=.24):
    obs=dict(crop=dict(left=side in ('left','both'),right=side in ('right','both')),
             bounds=[350,0,1279 if side=='right' else 900,719])
    rgb_from_base=np.array([[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
    return lateral_view_shift(obs,dict(point_base=[1.,0.,.8]),np.zeros(3),np.array([0.,1.]),
        rgb_from_base,np.diag([760.,760.,1.]),1280,limit)


def test_right_crop_moves_camera_right_without_claiming_a_centre():
    result=proposal('right')
    assert -.24<=result['tangent_shift_m']<-.04
    assert not result['centre_was_measured'] and not result['free_space_authority']


def test_left_crop_moves_camera_left():
    assert .04<proposal('left')['tangent_shift_m']<=.24


@pytest.mark.parametrize('side',['both','none'])
def test_two_sided_or_absent_crop_does_not_invent_lateral_direction(side):
    assert proposal(side) is None


def test_observation_shift_remains_bounded():
    assert abs(proposal('right',.12)['tangent_shift_m'])<=.12


@pytest.fixture
def policy(monkeypatch):
    import sys
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    c=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v12.json')
    p=OperablePolicy(c,'sink')
    p.edge.current=lambda:dict(tangent=np.array([0.,1.]),yaw=0.)
    p.clipped_view_observation=dict(sequence=10,time_s=1.,crop=dict(left=False,right=True),bounds=[350,0,1279,719])
    p.target.rgb_from_base=np.array([[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
    p.adapter.kr=np.diag([760.,760.,1.])
    yield p
    p.shutdown()


def run(policy):
    return policy._select_clipped_view(SimpleNamespace(time_s=1.5),np.zeros(3),dict(point_base=[1.,0.,.8]),dict(observe_since_s=1.))


def test_known_free_path_is_required_and_budget_is_shared(policy,monkeypatch):
    circle=SimpleNamespace(clear=lambda p:True,plan=lambda q,p:np.array([q[:2],p]))
    monkeypatch.setattr(policy,'_planning_circle',lambda:circle)
    assert run(policy)
    assert policy.recovery.attempts==1 and policy.view_correction is not None
    assert policy.target.fix is None and policy.target.region is None
    assert policy.transit_role=='target' and np.linalg.norm(policy.transit_path[-1])<=.24


def test_occupied_view_endpoint_cannot_authorize_reposition(policy,monkeypatch):
    monkeypatch.setattr(policy,'_planning_circle',lambda:SimpleNamespace(clear=lambda p:False))
    assert not run(policy) and policy.recovery.attempts==0 and policy.transit_path is None


def test_disconnected_view_cannot_authorize_reposition(policy,monkeypatch):
    monkeypatch.setattr(policy,'_planning_circle',lambda:SimpleNamespace(clear=lambda p:True,plan=lambda *a:None))
    assert not run(policy) and policy.target.fix is None


def test_old_view_before_current_stopped_observation_is_rejected(policy):
    policy.clipped_view_observation['time_s']=.9
    assert not run(policy)


def test_original_recovery_budget_cannot_be_extended(policy):
    policy.recovery.attempts=policy.op['maximum_recoveries']
    assert not run(policy)


def test_cumulative_view_displacement_is_bounded(policy):
    policy.view_correction_origin=np.array([0.,.2])
    assert not run(policy)
