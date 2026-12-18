"""V3 active-loop removal, measured settling, certificate invalidation and rank rejection."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_circular_navigation import config,policy
from rgbdnav.odometry import Tracking


def test_no_retired_action_planners_are_constructed(policy):
    for name in ('body_planner','observation_planner','observation_tasks','semantic_search_memory',
                 'target_bearings','docking_candidates','planner'):
        assert not hasattr(policy,name),name


def feed(odom,t,velocity,reference):
    odom.reference=(None,None,None,reference)
    return odom.navigation_pivot_allowed(t,[velocity,0],[velocity,0])


def test_actual_slow_speed_reduces_wait_without_skipping_stopped_reference(policy):
    odom=policy.odometry
    assert not feed(odom,0.,.03,-.1)
    assert not feed(odom,.1,0.,0.)
    assert not feed(odom,.2,0.,.1)
    assert not feed(odom,.3,0.,.2)
    assert feed(odom,.4,0.,.3)
    assert odom.navigation_pivot_diagnostic['conservative_settling_s']==pytest.approx(.15)
    assert not odom.navigation_pivot_diagnostic['translation_directly_measured']


@pytest.mark.parametrize('invalid',[[float('nan'),0],None])
def test_missing_feedback_cannot_reuse_short_settling_history(policy,invalid):
    odom=policy.odometry
    feed(odom,0.,.03,-.1)
    odom.navigation_pivot_allowed(.1,[0,0],invalid)
    assert not feed(odom,.2,0.,.1)
    assert odom.navigation_pivot_diagnostic['fixed_speed_cap_used']
    assert odom.navigation_pivot_diagnostic['conservative_settling_s']==pytest.approx(.35)


def test_observation_gap_returns_to_original_conservative_settle(policy):
    odom=policy.odometry
    feed(odom,0.,.01,-.1)
    assert not feed(odom,10.,0.,9.9)
    assert odom.navigation_pivot_diagnostic['fixed_speed_cap_used']


def test_full_lease_reused_only_for_identical_current_inputs(policy):
    pose=np.zeros(3);command=np.array([.12,0.]);applied=np.zeros(2)
    assert policy._lease_safe(pose,applied,command)
    assert policy._lease_safe(pose,applied,command)
    assert policy.lease_evaluations==1 and policy.lease_cache_hits==1
    assert policy._lease_safe(pose,applied,np.array([.11,0.]))
    assert policy.lease_evaluations==2
    policy.grid.time+=.1
    assert policy._lease_safe(pose,applied,command)
    assert policy.lease_evaluations==3


def test_new_obstacle_revokes_previous_full_lease(policy):
    pose=np.zeros(3);command=np.array([.12,0.]);applied=np.zeros(2)
    assert policy._lease_safe(pose,applied,command)
    ij=policy.grid.cells(np.array([[.36,0]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.revision+=1
    assert not policy._lease_safe(pose,applied,command)
    assert policy.lease_evaluations==2


def test_transit_gate_uses_native_lease_without_arbitrary_extra_sweep(policy,monkeypatch):
    def unused(*args,**kwargs):raise AssertionError('Retired constant-speed sweep executed')
    monkeypatch.setattr(policy.checker,'motion',unused)
    assert policy._gate(np.zeros(3),np.array([.12,0.]))
    assert policy.lease_evaluations==1


def test_unobservable_single_wall_still_rejects_all_sampling_densities(policy):
    depth=np.full((512,512),1.5,np.float32)
    policy.odometry.depth_reference=depth
    assert policy.odometry.depth_motion_fit(depth) is None
    assert all(not r['accepted'] for r in policy.odometry.depth_motion_diagnostic['attempts'])


def test_tracking_loss_stops_without_integrating_or_invoking_legacy_flow(policy,monkeypatch):
    p=policy;p.stage=2;p.phase='transit'
    frame=SimpleNamespace(time_s=1.,sequence=10,validate=lambda c:frame)
    monkeypatch.setattr(p.adapter,'aligned_depth_grid',lambda f:f)
    monkeypatch.setattr(p.odometry,'step',lambda f:Tracking(np.zeros(3),False,0,'measured_rejection'))
    def forbidden(*args,**kwargs):raise AssertionError('Tracking loss cannot create geometry or action')
    monkeypatch.setattr(p.grid,'integrate',forbidden)
    monkeypatch.setattr(p,'_travel',forbidden)
    row=p.step_native(frame,[.12,0])
    assert row['command_vw']==[0.,0.] and not row['all_early_brakes_certified']
    assert row['v3_observation_loop']['lease_evaluations']==0


def test_zero_progress_keeps_original_timeout(policy):
    policy.last_moved_pose=np.zeros(3);policy.last_moved_s=0.
    policy._update_zero_progress_timeout(SimpleNamespace(time_s=1.),np.zeros(2),True)
    policy._update_zero_progress_timeout(SimpleNamespace(time_s=8.9),np.zeros(2),True)
    assert not policy.terminal
    policy._update_zero_progress_timeout(SimpleNamespace(time_s=9.),np.zeros(2),True)
    assert policy.terminal and policy.status=='nav3d_no_certified_progress'
