"""A view move must survive route reconnection and outward view expansion."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.operable import OperablePolicy
import rgbd_v4.operable as module


@pytest.fixture
def policy(monkeypatch):
    import sys
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    config=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v14.json')
    p=OperablePolicy(config,'sink')
    p.edge.current=lambda:dict(normal=np.array([-1.,0.]),tangent=np.array([0.,1.]),yaw=0.)
    p.view_correction=dict(point=[1.,.20],source_sequence=100,source_time_s=10.,
        tangent_shift_m=.20,centre_was_measured=False,free_space_authority=False)
    p.view_correction_origin=np.array([1.,0.])
    p.staging_gap_floor=.4
    p._planning_circle=lambda:SimpleNamespace(clear=lambda point:True,
        plan=lambda pose,point:np.array([pose[:2],point]))
    yield p
    p.shutdown()


def test_reconnection_retains_lateral_observation_goal(policy):
    assert policy._select_dock(SimpleNamespace(time_s=12.),np.array([1.,.19,0.]))
    np.testing.assert_allclose(policy.transit_path[-1],[1.,.20])
    assert policy.staging_region['purpose']=='complete_same_instance_view'


def test_outward_expansion_preserves_tangent_and_original_source(policy):
    assert policy._widen_pending_view(SimpleNamespace(time_s=12.),np.array([1.,.20,0.]))
    np.testing.assert_allclose(policy.transit_path[-1],[.95,.20])
    np.testing.assert_allclose(policy.view_correction_origin,[.95,0.])
    assert policy.view_correction['source_time_s']==10.
    assert policy.view_correction['source_sequence']==100
    assert policy.staging_gap_floor==pytest.approx(.45)


def test_view_expansion_keeps_original_half_metre_limit(policy):
    for stamp in (12.,13.):
        assert policy._widen_pending_view(SimpleNamespace(time_s=stamp),np.array([1.,.20,0.]))
    before=policy.view_correction.copy()
    assert not policy._widen_pending_view(SimpleNamespace(time_s=14.),np.array([1.,.20,0.]))
    assert policy.view_correction==before and policy.staging_gap_floor==pytest.approx(.5)


def test_occupied_observation_goal_cannot_be_reconnected(policy):
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda point:False)
    assert not policy._select_dock(SimpleNamespace(time_s=12.),np.zeros(3))
    assert policy.transit_path is None and policy.target.fix is None


def test_disconnected_expansion_does_not_move_goal_or_expand_budget(policy):
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda point:True,plan=lambda *args:None)
    before=policy.view_correction.copy()
    assert not policy._widen_pending_view(SimpleNamespace(time_s=12.),np.zeros(3))
    assert policy.view_correction==before and policy.staging_gap_floor==.4
    np.testing.assert_allclose(policy.view_correction_origin,[1.,0.])


def test_observation_plan_does_not_create_identity_or_free_space(policy):
    assert policy._select_dock(SimpleNamespace(time_s=12.),np.zeros(3))
    assert policy.target.fix is None and policy.target.region is None
    assert not policy.view_correction['free_space_authority']
    assert not policy.view_correction['centre_was_measured']


def test_invalid_edge_direction_cannot_expand_view(policy):
    policy.edge.current=lambda:dict(normal=np.array([-2.,0.]),yaw=0.)
    assert not policy._widen_pending_view(SimpleNamespace(time_s=12.),np.zeros(3))
    assert policy.staging_gap_floor==.4


def test_reset_next_goal_clears_pending_observation_destination(policy):
    policy.reset_goal_observation('board')
    assert policy.view_correction is None and policy.view_correction_origin is None
