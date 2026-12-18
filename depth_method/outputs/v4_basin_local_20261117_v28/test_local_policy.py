"""Local behavioral checks; these do not claim a full release engineering gate."""
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v27'
sys.path[:0]=[str(OUT),str(C/'source/depth_method'),str(C/'source/our_method')]
from local_policy import observation_choice,near_side_offsets,local_servo,BasinLocalPolicy
PROFILE=json.loads((C/'source/depth_method/config/femto_depth_v4_target_centered_v27.json').read_text())
S=PROFILE['v4'];OP=PROFILE['operable'];POSE=np.zeros(3);CENTER=np.array([3.,0.,.8])

def routes(clear=lambda q:True,plan=None):
    return SimpleNamespace(clear=clear,plan=plan or (lambda p,q:np.array([p[:2],q])))

def choose(r):return observation_choice(r,CENTER,POSE,1.5,S,OP['clipped_view_lateral_limit_m'])

def test_radial_is_first_and_faces_target_side():
    q,path,attempts=choose(routes())
    np.testing.assert_allclose(q,[1.5,0.],atol=1e-12)
    assert len(attempts)==1 and attempts[0]['offset_rad']==0 and len(path)==2

def test_blocked_radial_uses_nearest_near_side_arc():
    q,path,a=choose(routes(clear=lambda q:abs(q[1])>.1))
    assert len(a)==2 and abs(a[-1]['offset_rad'])==.3
    assert (q-CENTER[:2])@(POSE[:2]-CENTER[:2])>0

def test_free_endpoint_without_route_is_not_accepted():
    q,path,a=choose(routes(plan=lambda p,q:None if abs(q[1])<.1 else np.array([p[:2],q])))
    assert not a[0]['clear_path'] and path is not None and abs(q[1])>.1

def test_near_arc_precedes_outward_observation():
    q,path,a=choose(routes(clear=lambda q:np.linalg.norm(q-CENTER[:2])>1.51))
    assert len(a)>len(near_side_offsets(S))
    assert all(x['radius_m']==1.5 for x in a[:-1])
    assert a[-1]['offset_rad']==0 and a[-1]['radius_m']>1.5

def test_all_blocked_has_no_destination_or_motion_permission():
    q,path,a=choose(routes(clear=lambda q:False))
    assert q is None and path is None and all(not x['clear_path'] for x in a)

def test_offsets_never_choose_basin_back_side():
    assert max(abs(x) for x in near_side_offsets(S))<=math.pi/2

def test_suitable_current_position_does_not_force_retreat():
    center=np.array([1.2,0.,.8])
    q,path,a=observation_choice(routes(),center,POSE,1.5,S,OP['clipped_view_lateral_limit_m'])
    np.testing.assert_allclose(q,POSE[:2]);assert path is None

def live():return dict(valid=True,center_error=0.,centering_yaw_error_rad=0.,source_age_s=.1,identity_age_s=.1)
def gap():return dict(valid=True,associated_with_target=True,front_gap_m=.4)

def test_no_front_can_still_request_forward_with_current_range():
    cmd,_=local_servo(live(),gap(),S)
    assert 0<cmd[0]<=S['local_speed_m_s'] and cmd[1]==0

def test_partial_identity_does_not_restamp_old_reference():
    target=dict(live(),source_age_s=5.,horizontal_complete=True,
        center_source='locked_region_reprojection_with_current_partial_identity')
    original=copy.deepcopy(target);cmd,_=local_servo(target,gap(),S)
    assert cmd[0]>0 and target==original

def test_old_identity_cannot_authorize_forward():
    cmd,reason=local_servo(dict(live(),identity_age_s=S['local_source_age_s']+.1),gap(),S)
    assert not cmd.any() and reason=='identity_unavailable'

@pytest.mark.parametrize('g',[dict(valid=False),dict(valid=True,associated_with_target=False,front_gap_m=.4)])
def test_missing_or_unrelated_depth_does_not_count_as_target(g):
    cmd,_=local_servo(live(),g,S);assert not cmd.any()

def test_large_bearing_error_turns_before_advance():
    cmd,_=local_servo(dict(live(),center_error=.2,centering_yaw_error_rad=.2),gap(),S)
    assert cmd[0]==0 and cmd[1]>0

def test_too_close_does_not_advance():
    cmd,_=local_servo(live(),dict(gap(),front_gap_m=S['minimum_gap_m']-.01),S)
    assert not cmd.any()

def test_fresh_stopped_pair_finishes_checkpoint_without_front():
    p=BasinLocalPolicy.__new__(BasinLocalPolicy)
    p.transfer_state='observe';p.transfer_observe_since=1.;p.op=OP
    p.target=SimpleNamespace(association_diagnostics=dict(reason='stopped_complete_pair_committed',
        confirmation_times_s=[1.2,1.7]),fix=dict(time_s=1.7,sequence=17),
        source=dict(point=np.array([2.,0.,.8])),region_updates=0,geometry_revision=0)
    p.edge=SimpleNamespace(current=lambda:pytest.fail('Checkpoint cannot require front'))
    events=[];p._invalidate_plans=lambda reason,t:events.append(reason)
    p._update_transfer_observation(SimpleNamespace(time_s=1.8),POSE,True)
    assert p.transfer_state=='complete' and not p.transfer_required and len(events)==1

def test_old_pair_cannot_finish_new_checkpoint():
    p=BasinLocalPolicy.__new__(BasinLocalPolicy)
    p.transfer_state='observe';p.transfer_observe_since=1.
    p.target=SimpleNamespace(association_diagnostics=dict(reason='stopped_complete_pair_committed',
        confirmation_times_s=[.5,1.2]),fix=dict(time_s=1.2,sequence=12))
    p._update_transfer_observation(SimpleNamespace(time_s=1.3),POSE,True)
    assert p.transfer_state=='observe'
