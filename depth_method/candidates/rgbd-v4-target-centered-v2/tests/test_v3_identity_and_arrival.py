"""Regression for visible board rejection and unnecessary committed-entry exit."""
from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
import pytest
from test_v3_circular_navigation import config, policy
from test_v3_staging_reselection import measured_target
from femto_dev.stage2_docking3d import AnchoredSurfaceTracker
from rgbdnav.contracts import base_from_optical, transform
from femto_dev.stage2_slam import move_points
from rgbd_v3.arrival import assess
import rgbd_v3.policy as module


def frame(sequence, stamp):
    return SimpleNamespace(sequence=sequence,time_s=stamp,rgb=np.zeros((64,64,3)))


def board_fixture(config):
    x,y=np.meshgrid(np.linspace(1.60,1.90,12),np.linspace(-.18,.18,12))
    board=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.872)))
    y,z=np.meshgrid(np.linspace(-.4,.4,12),np.linspace(.78,.85,12))
    support=np.column_stack((np.full(y.size,1.5),y.ravel(),z.ravel()))
    v,u=np.meshgrid(np.arange(2,14),np.arange(2,14),indexing='ij')
    uv=np.column_stack((np.r_[u.ravel(),u.ravel()],np.r_[v.ravel(),v.ravel()+24]))
    mask=np.zeros((64,64),bool);mask[v,u]=True
    support_mask=np.zeros_like(mask);support_mask[v+24,u]=True
    detection=dict(mask=mask,score=.9,surfaces=[dict(mask=support_mask,score=.9)])
    tracker=AnchoredSurfaceTracker(config,'board',None,SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p))
    def install(points):
        world=np.vstack((points,support))
        optical=transform(world,np.linalg.inv(base_from_optical(config['camera'])))
        tracker.adapter=SimpleNamespace(project=lambda f:(None,optical,None,None,None,uv,np.ones(len(world),bool)))
    install(board)
    for seq in range(3):tracker.update_native(frame(seq,seq*.5),np.zeros(3),[detection])
    assert tracker.complete_anchor and tracker.fix.get('object_depth_reference')
    return tracker,detection,board,install


def test_visible_board_above_facade_refreshes_identity_without_geometry(config):
    tracker,detection,board,install=board_fixture(config)
    old=deepcopy(tracker.fix);detection['surfaces']=[]
    tracker.update_native(frame(4,2.),np.zeros(3),[detection]);tracker.reanchor()
    assert tracker.confirmed(2.) and tracker.fix['sequence']==4
    for key in ('center','surface','normal','finite_edge_tangent_interval_m','surface_source_height_range_m'):
        assert np.array_equal(tracker.fix[key],old[key])
    assert tracker.fix['geometry_source_time_s']==old['geometry_source_time_s']
    assert tracker.fix['object_depth_reference']==old['object_depth_reference']
    assert tracker.fix['identity_only_current_depth']
    assert tracker.fix['identity_current_depth']['identity_reference_kind']=='measured_object_extent'
    assert not tracker.fix['identity_current_depth']['free_space_authority']


@pytest.mark.parametrize('kind',['other_height','other_object','no_detection','ambiguous','unanchored',
    'stale_reference','missing_reference','duplicate','out_of_order','nonfinite','low_score'])
def test_object_identity_cannot_accept_missing_wrong_or_stale_evidence(config,kind):
    tracker,detection,board,install=board_fixture(config)
    detection['surfaces']=[];observations=[detection];seq=4;stamp=2.
    if kind=='other_height':board[:,2]+=.08
    if kind=='other_object':board[:,1]+=.5
    if kind=='no_detection':observations=[]
    if kind=='ambiguous':observations.append(deepcopy(detection))
    if kind=='unanchored':tracker.complete_anchor=False
    if kind=='stale_reference':tracker.fix['object_depth_reference']['source_time_s']=-60.
    if kind=='missing_reference':tracker.fix.pop('object_depth_reference')
    if kind=='duplicate':seq=2;stamp=1.
    if kind=='out_of_order':seq=1;stamp=.5
    if kind=='nonfinite':board[:,2]=np.nan
    if kind=='low_score':detection['score']=.1
    install(board);old=deepcopy(tracker.fix)
    if kind in ('duplicate','out_of_order'):
        with pytest.raises(ValueError,match='Repeated target frame'):
            tracker.update_native(frame(seq,stamp),np.zeros(3),observations)
        assert tracker.fix['sequence']==old['sequence']
        return
    tracker.update_native(frame(seq,stamp),np.zeros(3),observations)
    assert tracker.fix['sequence']==old['sequence']
    assert not tracker.association_diagnostics['accepted']


def test_object_reference_follows_graph_correction_and_keeps_its_age(config):
    tracker,detection,board,install=board_fixture(config)
    reference=deepcopy(tracker.fix['object_depth_reference']);delta=np.array([.7,-.2,.5])
    tracker.slam.source_pose=lambda a,p:delta
    tracker.reanchor();install(move_points(board,delta));detection['surfaces']=[]
    tracker.update_native(frame(4,2.),np.zeros(3),[detection]);tracker.reanchor()
    assert tracker.fix['sequence']==4
    assert tracker.fix['object_depth_reference']==reference
    assert tracker.fix['identity_only_current_depth']


def entry(policy):
    measured_target(policy,[.25,0.,0.]);policy.selected_standoff=.16
    assert policy._prepare_local_entry(frame(15,1.5),np.zeros(3)) is not None
    original=policy.target.candidate_pose
    return original


def test_small_target_update_keeps_same_trajectory_when_arrival_window_valid(policy):
    original=entry(policy);identifier=policy.dock_plan.identifier
    policy.target.candidate_pose=lambda *a:original(*a)+np.array([0.,.044875,.0033838])
    command=policy._align(frame(16,1.6),np.zeros(3),True)
    assert command[0]>0 and policy.phase=='entry'
    assert policy.dock_plan.identifier==identifier and policy.entry_replans==0
    assert policy.entry_target_assessment['valid']


@pytest.mark.parametrize('shift',[[0.,.075,0.],[.055,0.,0.],[0.,0.,math.radians(4)]])
def test_target_update_outside_reserved_arrival_window_stops_for_recovery(policy,shift):
    original=entry(policy)
    policy.target.candidate_pose=lambda *a:original(*a)+np.array(shift)
    assert not policy._align(frame(16,1.6),np.zeros(3),True).any()
    assert policy.phase=='recovery_brake' and not policy.entry_target_assessment['valid']


def test_remaining_obstacle_still_vetoes_target_update_with_valid_endpoint(policy,monkeypatch):
    entry(policy);monkeypatch.setattr(module,'path_clear',lambda *a:False)
    assert not policy._align(frame(16,1.6),np.zeros(3),True).any()
    assert policy.phase=='recovery_brake' and policy.recovery_reason=='entry_remaining_map_changed'


def test_native_braking_gate_still_vetoes_retained_entry(policy,monkeypatch):
    entry(policy);monkeypatch.setattr(policy,'_gate',lambda *a:False)
    assert not policy._align(frame(16,1.6),np.zeros(3),True).any()
    assert policy.phase=='recovery_brake'


def test_unconfirmed_endpoint_resets_stopped_confirmation(policy):
    entry(policy);policy.confirm_started=1.;policy.confirm_sequences={1,2}
    policy.target.confirmed=lambda t:False
    policy._align(frame(17,2.),policy.dock_plan.poses[-1],True)
    assert policy.confirm_started is None and not policy.confirm_sequences and not policy.terminal


def test_endpoint_reserve_does_not_relax_final_original_arrival_window():
    goal=np.zeros(3)
    assert assess([0.,.079,0.],goal,.12)['valid']
    assert not assess([0.,.079,0.],goal,.12,.012,.025)['valid']
    assert not assess([0.,.081,0.],goal,.12)['valid']
    assert not assess([-.061,0.,0.],goal,.12)['valid']
