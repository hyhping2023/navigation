"""A measured hypothesis gets bounded views without becoming docking authority."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_circular_navigation import config, policy


def candidate(p, center=(2., 0., .85), stamp=1.):
    p.target.fix=dict(center=np.asarray(center),time_s=stamp,sequence=int(stamp*10),
        finite_surface_validated=True)
    p.target.complete_anchor=False
    p.odometry.navigation_pivot_diagnostic=dict(enabled=True)
    p.grid.time=2.;p.grid.free_at.fill(2.)


def step(p, stamp=2., pose=(0.,0.,0.), stopped=True):
    return p._travel(SimpleNamespace(time_s=stamp),np.asarray(pose),stopped)


def test_metric_candidate_preempts_opposite_exploration_and_stops_for_new_views(policy):
    candidate(policy)
    policy.transit_role='exploration';policy.transit_path=np.array([[0,0],[-.6,0]])
    assert not step(policy).any()
    assert policy.transit_role=='candidate_observation'
    assert policy.transit_path is None and policy.dock_plan is None
    assert not policy.target.complete_anchor and policy.stage==2


def test_candidate_turn_faces_measured_position_and_keeps_native_gate(policy,monkeypatch):
    candidate(policy,center=(0.,2.,.85));calls=[]
    monkeypatch.setattr(policy,'_gate',lambda pose,command:calls.append(command.copy()) or True)
    cmd=step(policy)
    assert cmd[0]==0 and 0<cmd[1]<=.3 and len(calls)==1


def test_rejected_candidate_turn_cannot_authorize_motion(policy,monkeypatch):
    candidate(policy,center=(0.,2.,.85))
    monkeypatch.setattr(policy,'_gate',lambda *args:False)
    assert not step(policy).any()


def test_candidate_pivot_needs_original_settled_reference(policy):
    candidate(policy,center=(0.,2.,.85))
    policy.odometry.navigation_pivot_diagnostic=dict(enabled=False)
    assert not step(policy).any()
    assert policy.status=='v3_wait_for_settled_pivot_reference'


def test_hold_requires_actual_stop_and_fresh_observation_interval(policy):
    candidate(policy)
    assert not step(policy,stopped=False).any()
    assert policy.candidate_inspection.hold_since is None
    step(policy,stamp=3.)
    assert policy.candidate_inspection.hold_since==3.
    assert not step(policy,stamp=4.4).any()
    assert policy.transit_path is None


def test_short_observation_prefix_keeps_map_identity_and_speed(policy):
    candidate(policy);before=policy.grid.occupied.copy();old_time=policy.target.fix['time_s']
    step(policy);step(policy,stamp=3.5)
    path=policy.transit_path
    assert path is not None and np.linalg.norm(np.diff(path,axis=0),axis=1).sum()<=.45
    assert all(policy.circle.segment(a,b) for a,b in zip(path[:-1],path[1:]))
    cmd=step(policy,stamp=3.6)
    assert 0<cmd[0]<=.12 and policy.dock_plan is None
    assert np.array_equal(before,policy.grid.occupied) and policy.target.fix['time_s']==old_time
    assert not policy.target.complete_anchor


@pytest.mark.parametrize('bad', ['old','future','nan','unvalidated'])
def test_invalid_candidate_does_not_take_over(policy,bad):
    candidate(policy)
    if bad=='old':policy.target.fix['time_s']=-40.
    if bad=='future':policy.target.fix['time_s']=3.
    if bad=='nan':policy.target.fix['center'][0]=np.nan
    if bad=='unvalidated':policy.target.fix['finite_surface_validated']=False
    assert policy.candidate_inspection.command(policy,SimpleNamespace(time_s=2.),np.zeros(3),True) is None
    assert policy.candidate_inspection.started is None


def test_new_observations_do_not_reset_bounded_inspection_clock(policy):
    candidate(policy);step(policy)
    policy.target.fix.update(time_s=13.,sequence=130)
    policy.candidate_inspection.command(policy,SimpleNamespace(time_s=14.),np.zeros(3),True)
    assert policy.candidate_inspection.phase=='finished'
    assert policy.candidate_inspection.reason=='observation_budget_exhausted'
    assert policy.transit_path is None
    assert policy.candidate_inspection.command(policy,SimpleNamespace(time_s=14.1),np.zeros(3),True) is None


def test_confirmation_preempts_observation_without_direct_stage3(policy,monkeypatch):
    candidate(policy);step(policy)
    policy.target.complete_anchor=True
    policy.target.candidate_pose=lambda *args:np.array([1.,0.,0.])
    step(policy,stamp=2.1)
    assert policy.transit_role=='target' and policy.stage==2
    assert policy.candidate_inspection.reason=='confirmed_target_preempts_observation'


def test_geometry_correction_uses_current_reanchored_center(policy,monkeypatch):
    candidate(policy);step(policy)
    policy.target.fix['center']=np.array([0.,2.,.85])
    monkeypatch.setattr(policy,'_gate',lambda *args:True)
    assert step(policy,stamp=2.1)[1]>0


def test_new_task_epoch_gets_separate_bounded_inspection(policy):
    candidate(policy);step(policy)
    policy.candidate_inspection.finish(policy,'exhausted')
    policy.epoch='new-task';candidate(policy,stamp=5.)
    step(policy,stamp=6.)
    assert policy.candidate_inspection.started==6.
    assert policy.candidate_inspection.moves==0
