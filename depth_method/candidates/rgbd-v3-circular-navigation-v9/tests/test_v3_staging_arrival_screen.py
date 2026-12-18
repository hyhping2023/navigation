"""Do not select an ideal short curve that fails at normal arrival error."""
from types import SimpleNamespace
import numpy as np
from test_v3_circular_navigation import config,policy
from test_v3_staging_reselection import measured_target
from rgbd_v3.trajectory import arrival_curve_screen,entry_curve,transit_command
from rgbdnav.planning import advance


def test_arrival_screen_rejects_short_ideal_entry_but_accepts_longer_entry():
    assert entry_curve([0,0,0],[.08,0,0]) is not None
    assert not arrival_curve_screen([0,0,0],[.08,0,0],.012)
    assert arrival_curve_screen([0,0,0],[.18,0,0],.012)


def test_reselected_entry_survives_actual_forward_follower_arrival_error(policy):
    measured_target(policy,[.14,.06,0.]);policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    pose=np.zeros(3);path=policy.transit_path.copy()
    for _ in range(1000):
        command,done=transit_command(pose,path,.15,endpoint_tolerance=.012)
        if done:break
        pose=advance(pose,command,.1)
    assert done and np.linalg.norm(pose[:2]-path[-1])<=.012
    pose[2]=policy.dock_plan.staging[2]
    assert entry_curve(pose,policy.dock_plan.poses[-1]) is not None
    policy.stage=3;policy.phase='entry_turn';policy.staging_observe_since=1.
    assert policy._align(SimpleNamespace(time_s=2.),pose,True)[0]>0
    assert policy.entry_committed and policy.entry_replans==1


def test_screen_is_not_an_authority_to_skip_actual_stopped_entry_collision_check(policy,monkeypatch):
    measured_target(policy,[.14,.06,0.]);policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    staging=policy.dock_plan.staging.copy();policy.stage=3;policy.phase='entry_turn';policy.staging_observe_since=1.
    import rgbd_v3.policy as module
    monkeypatch.setattr(module,'path_clear',lambda *a:False)
    assert not policy._align(SimpleNamespace(time_s=2.),staging,True).any()
    assert not policy.entry_committed
