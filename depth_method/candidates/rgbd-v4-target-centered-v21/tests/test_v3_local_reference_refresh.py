"""Keep the original endpoint windows while avoiding unnecessary far observation."""
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_frontal_handover import verify,frame


def test_tangent_update_with_valid_old_and_new_endpoint_commits(policy):
    f=verify(policy)
    policy.target.candidate_pose=lambda gap,lateral:np.array([.45-(gap-.12),.04+lateral,0.])
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==3 and policy.entry_committed
    assert f.last['changed_reference_endpoint_still_compatible']
    assert np.allclose(policy.dock_plan.poses[-1],[.45,0.,0.])


def test_large_normal_change_keeps_original_arrival_veto(policy):
    f=verify(policy)
    policy.target.candidate_pose=lambda gap,lateral:np.array([.6,lateral,0.])
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed and f.state=='view_select'
    assert f.prefer_current_view


def test_current_circle_can_be_reobserved_without_far_route(policy):
    f=verify(policy);f.prefer_current_view=True
    assert f._view(policy,frame(),np.zeros(3))
    assert np.allclose(f.candidate.staging,np.zeros(3)) and f.view_attempts==1
    assert f.state=='view_route' and not policy.entry_committed


def test_unknown_current_circle_does_not_authorize_local_reobservation(policy):
    f=verify(policy);f.prefer_current_view=True
    policy.grid.free_at[:]=-np.inf;policy.grid.revision+=1
    assert not f._view(policy,frame(),np.zeros(3))
    assert not policy.entry_committed


def test_recovery_return_prefers_fresh_current_view(policy):
    f=verify(policy);policy.recovery_exit=True
    policy._complete_exit()
    assert policy.frontal.prefer_current_view and policy.stage==2 and policy.entry_replans==0
    assert not policy.entry_committed


def test_next_goal_exit_keeps_first_wide_view(policy):
    f=verify(policy);policy.recovery_exit=False
    policy._complete_exit()
    assert not policy.frontal.prefer_current_view and policy.stage==2


def test_stage2_circle_pivot_uses_existing_fast_angular_limit(policy,monkeypatch):
    f=verify(policy)
    monkeypatch.setattr(policy,'_waiting_for_pivot_reference',lambda command:False)
    command,done=f._pivot(policy,np.zeros(3),1.,True,.02)
    assert command.tolist()==[0.,.4] and not done
    assert policy._lease_safe(np.zeros(3),np.zeros(2),command)


def test_compatible_reference_update_still_rejects_actual_occupied_path(policy):
    f=verify(policy)
    policy.target.candidate_pose=lambda gap,lateral:np.array([.45-(gap-.12),.04+lateral,0.])
    ij=policy.grid.cells(np.array([[.70,0.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.hit_z[tuple(ij)]=.8;policy.grid.revision+=1
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed
