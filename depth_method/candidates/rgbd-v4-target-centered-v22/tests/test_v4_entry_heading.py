"""A small certified yaw correction can resolve a false staging/entry loop."""
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.entry_heading import shared_entry_heading
from rgbd_v4.operable import OperablePolicy
import rgbd_v4.operable as module


class Projection:
    def __init__(self):
        self.fix=dict(sequence=100,time_s=10.,horizontal_complete=True)
        self.region={};self.valid=True
    def live(self,pose,stamp):
        dx=.8-pose[0];dy=.08-pose[1];c,s=math.cos(pose[2]),math.sin(pose[2])
        x=c*dx+s*dy-.05;y=-s*dx+c*dy-.03
        return dict(valid=self.valid,center_error=-.6*y/x,
            centering_yaw_error_rad=math.atan2(y,x),horizontal_complete=True,
            source_sequence=100,source_time_s=10.,source_age_s=stamp-10.)


def propose(target=None):
    return shared_entry_heading(target or Projection(),np.zeros(3),.3,10.1,.05,math.radians(3),.05)


def test_front_and_current_view_can_pass_while_final_view_fails():
    t=Projection()
    assert .05<math.radians(3) and abs(t.live(np.zeros(3),10.1)['center_error'])<.05
    assert abs(t.live(np.array([.3,0.,0.]),10.1)['center_error'])>.05
    result=propose(t)
    assert result is not None and 0<result['rotation_rad']<math.radians(5)
    assert abs(result['front_error_rad'])<=math.radians(3)
    assert abs(result['current_center_error'])<=.05 and abs(result['endpoint_center_error'])<=.05


def test_no_shared_window_cannot_produce_a_heading():
    assert propose(SimpleNamespace(live=lambda *args:dict(center_error=.2))) is None


def test_visual_correction_outside_front_window_is_rejected():
    t=SimpleNamespace(live=lambda p,s:dict(center_error=.2-p[2],centering_yaw_error_rad=.2))
    assert shared_entry_heading(t,np.zeros(3),.3,10.1,0.,math.radians(3),.05) is None


def test_missing_projection_does_not_invent_a_valid_view():
    assert propose(SimpleNamespace(live=lambda *args:{})) is None


def test_projection_proposal_cannot_refresh_semantic_source():
    t=Projection();t.valid=False
    assert propose(t) is not None
    assert t.fix['time_s']==10. and not t.valid


def test_nonfinite_entry_geometry_has_no_heading():
    assert shared_entry_heading(Projection(),np.zeros(3),math.nan,10.1,.05,.1,.05) is None


@pytest.fixture
def make_policy(monkeypatch):
    import sys
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    policies=[]
    def make(version='16',allowed=True):
        cfg=load_nav3d(Path(module.__file__).parents[1]/f'config/femto_depth_v4_target_centered_v{version}.json')
        p=OperablePolicy(cfg,'board');policies.append(p)
        p.target=Projection();p.stage=3;p.phase='entry_turn'
        p.travel_history=SimpleNamespace(record=lambda *args:None)
        p.edge.current=lambda:dict(yaw=.05,confirmations=2)
        p.edge_diagnostic=dict(valid=True,yaw_error_rad=.05)
        p._mapped_edge_ready=lambda:True
        p._waiting_for_pivot_reference=lambda command:False
        p._gate=lambda pose,command:allowed
        return p
    monkeypatch.setattr(module,'measured_gap',lambda f,*args:dict(valid=True,associated_with_target=True,
        front_gap_m=.5,source_time_s=f.time_s,points=100))
    yield make
    for p in policies:p.shutdown()


def test_entry_rotates_without_losing_stage_or_target(make_policy):
    p=make_policy();command=p._align(SimpleNamespace(time_s=10.1,sequence=101),np.zeros(3),True)
    assert p.stage==3 and p.phase=='entry_turn' and p.status=='v4_pre_entry_joint_heading'
    assert command[0]==0 and 0<command[1]<=.15
    assert p.target.fix['time_s']==10. and p.entry_reference_plan is None


def test_joint_heading_still_requires_original_motion_gate(make_policy):
    p=make_policy(allowed=False);command=p._align(SimpleNamespace(time_s=10.1,sequence=101),np.zeros(3),True)
    assert not command.any() and p.stage==3 and p.status=='v4_pre_entry_heading_rejected'


def test_parent_profile_preserves_recorded_reselection_behavior(make_policy):
    p=make_policy('15');command=p._align(SimpleNamespace(time_s=10.1,sequence=101),np.zeros(3),True)
    assert not command.any() and p.stage==2 and p.status=='v4_correct_final_view_before_entry'
