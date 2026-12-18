"""Faucet association, authority and stopped observation handover regressions."""
import copy,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.faucet_track import FaucetRegionTrack
from rgbd_v4.faucet_policy import FaucetPolicy
from rgbd_v4.faucet_config import PROFILE,SETTINGS
from rgbd_v4.route_config import PROFILE as OLD_PROFILE,SETTINGS as OLD_SETTINGS
from femto_dev.synchronous_execution import REMOVED_MODULES

def frame(seq=1,stamp=100.):return SimpleNamespace(sequence=seq,time_s=stamp,rgb=np.zeros((100,100,3),np.uint8))
def item(complete=True,point=None):
 point=np.array([2.,.3,1.2]) if point is None else np.array(point,float)
 return dict(bounds=dict(center_x=.5,center_y=50.,bounds=[40,20,60,80],crop=dict(left=not complete,right=False,top=False,bottom=False),horizontal_complete=complete,complete_view=complete),mask=np.ones((100,100),bool),score=.9,point=point,world=point,points=30)

@pytest.fixture
def track(monkeypatch):
 import rgbd_v4.faucet_track as m
 cfg=load_nav3d(Path(m.__file__).parents[1]/'config/femto_depth_v4_target_centered_v24.json')
 graph=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p)
 t=FaucetRegionTrack(cfg,'sink',SimpleNamespace(rgb_from_depth=np.eye(4),kr=np.array([[100,0,50],[0,100,50],[0,0,1.]])),graph)
 t.rgb_from_base=np.array([[0.,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]])
 t.source=dict(anchor=0,pose=np.zeros(3),point=np.array([2.,0,.7]));t.region=copy.deepcopy(t.source)
 t.region.update(sequence=0,time_s=90.,radius_m=.18)
 t.fix=dict(sequence=0,time_s=90.,horizontal_complete=True,crop=dict(left=False,right=False,top=False,bottom=False),mask_center=.5)
 t.surface_source=dict(anchor=0,pose=np.zeros(3),sequence=0,time_s=90.,points=np.array([[2.,0,.7]]),category='sink',source_kind='accepted_same_frame_mask_depth_samples')
 t.faucet_calibration=dict(anchor=0,pose=np.zeros(3),sequence=0,time_s=90.,faucet_point=np.array([2.,.3,1.2]),workarea_point=np.array([2.,0,.7]),surface=copy.deepcopy(t.surface_source))
 t.view_refresh_allowed_since_s=100.
 monkeypatch.setattr(t,'_measure_faucets',lambda *a:[item()]);monkeypatch.setattr(t,'_refresh_surface',lambda *a:None)
 return t

def test_original_numeric_profile():
 assert SETTINGS==OLD_SETTINGS and dict(PROFILE,revision=OLD_PROFILE['revision'])==OLD_PROFILE

def test_no_faucet_bootstrap_without_complete_sink_pair(track):
 t=track;t.faucet_calibration=None;t.fix=None;t._bind(frame(),np.zeros(3),[],[item()])
 assert t.faucet_calibration is None

def test_no_binding_to_different_component(track):
 t=track;t.faucet_calibration=None;t.fix['sequence']=1
 t._bind(frame(),np.zeros(3),[dict(identity_evidence=dict(method='sink_faucet_basin_pair_v1'),identity_part_mask=np.zeros((100,100),bool))],[item()])
 assert t.faucet_calibration is None

def test_binding_retains_measured_workarea_displacement(track):
 t=track;t.faucet_calibration=None;t.fix['sequence']=1
 t._bind(frame(),np.zeros(3),[dict(identity_evidence=dict(method='sink_faucet_basin_pair_v1'),identity_part_mask=np.ones((100,100),bool))],[item()])
 assert np.allclose(t.faucet_calibration['workarea_point']-t.faucet_calibration['faucet_point'],[0,-.3,-.5])

def test_ambiguous_faucets_rejected(track):
 assert track._select_faucet(frame(),np.zeros(3),[item(),item()]) is None

def test_distant_faucet_rejected(track):
 assert track._select_faucet(frame(),np.zeros(3),[item(point=[4,.3,1.2])]) is None

def test_wrong_faucet_height_rejected(track):
 assert track._select_faucet(frame(),np.zeros(3),[item(point=[2,.3,1.4])]) is None

def test_faucet_requires_current_depth(track):
 i=item();i['world']=i['point']=None
 assert track._select_faucet(frame(),np.zeros(3),[i]) is None

def test_graph_correction_applies_to_anchor(track,monkeypatch):
 monkeypatch.setattr(track.odometry,'source_pose',lambda *a:np.array([1.,0,0]))
 assert track._select_faucet(frame(),np.zeros(3),[item(point=[3,.3,1.2])]) is not None

def test_cropped_faucet_cannot_commit(track,monkeypatch):
 monkeypatch.setattr(track,'_measure_faucets',lambda *a:[item(False)])
 assert not track.update_native(frame(),np.zeros(3),[])
 assert track.association_diagnostics['reason']=='cropped_faucet_bearing_only' and track.fix['sequence']==0

def test_moving_complete_faucet_cannot_commit(track):
 track.view_refresh_allowed_since_s=None
 assert not track.update_native(frame(),np.zeros(3),[]) and track.fix['sequence']==0
 assert track.association_diagnostics['reason']=='complete_faucet_waiting_for_stop'

def test_two_stopped_observations_commit_original_workarea(track):
 assert not track.update_native(frame(),np.zeros(3),[])
 assert track.update_native(frame(2,100.5),np.zeros(3),[])
 assert track.fix['source_kind']=='current_faucet_depth_with_measured_workarea_offset'
 assert np.allclose(track.source['point'],[2.,0,.7])
 assert track.fix['workarea_calibration_time_s']==90. and not track.fix['workarea_extent_reobserved']

def test_too_close_observation_not_independent(track):
 track.update_native(frame(),np.zeros(3),[])
 assert not track.update_native(frame(2,100.1),np.zeros(3),[])

def test_moving_pose_breaks_stopped_pair(track):
 track.update_native(frame(),np.zeros(3),[])
 assert not track.update_native(frame(2,100.5),np.array([.02,0,0]),[])

def test_missing_faucet_resets_pending_consensus(track,monkeypatch):
 track.update_native(frame(),np.zeros(3),[])
 monkeypatch.setattr(track,'_measure_faucets',lambda *a:[])
 assert not track.update_native(frame(2,100.5),np.zeros(3),[])
 assert track.pending_view_measurement is None and not track.latest_observation['metric_ready']

def test_one_geometry_commit_per_stop_window(track):
 track.update_native(frame(),np.zeros(3),[]);track.update_native(frame(2,100.5),np.zeros(3),[])
 assert not track.update_native(frame(3,101.),np.zeros(3),[])
 assert track.association_diagnostics['reason']=='stopped_window_geometry_already_committed'

def test_new_faucet_view_does_not_claim_body_extent(track):
 track.update_native(frame(),np.zeros(3),[])
 assert track.latest_observation['complete_view'] and not track.latest_observation['workarea_complete']
 assert track.latest_observation['completeness_basis']=='associated_faucet_anchor'

def test_local_entry_does_not_move_aim_point(track):
 track.local_reference=dict(started_s=100.)
 before=copy.deepcopy(track.fix);assert not track.update_native(frame(),np.zeros(3),[])
 assert track.fix==before

@pytest.fixture
def policy(monkeypatch):
 for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
 import rgbd_v4.faucet_policy as m
 c=load_nav3d(Path(m.__file__).parents[1]/'config/femto_depth_v4_target_centered_v24.json')
 p=FaucetPolicy(c,'sink');p.stage=2;p.phase='transit';p.grid.time=100.;p.grid.current_pose=np.zeros(3)
 p.target.faucet_calibration={'sequence':0};p.current_applied=np.zeros(2)
 monkeypatch.setattr(p.odometry,'source_pose',lambda a,pose:pose)
 yield p;p.shutdown()

def test_geometry_refresh_keeps_same_applied_view_episode(policy):
 p=policy;p._select_view_turn(frame(),np.zeros(3),.8);p.recovery.issue(frame(),[0,.2]);p.recovery.observe_applied(frame(2,100.1),[0,.1])
 old=p.recovery.active;p._invalidate_plans('associated_front_geometry_changed',100.2)
 assert p.recovery.active is old and old['settle_for_current_geometry'] and p.recovery.attempts==1

def test_visible_anchor_waits_for_actual_stopped_consensus(policy):
 p=policy;p._select_view_turn(frame(),np.zeros(3),.8);p.recovery.issue(frame(),[0,.2])
 p.target.latest_observation=dict(completeness_basis='associated_faucet_anchor',complete_view=True,metric_ready=True,time_s=100.)
 p.target.fix=dict(time_s=90.)
 assert not p._execute_action(frame(),np.zeros(3),True).any()
 assert p.recovery.active is not None and p.status=='v24_settle_faucet_observation'

def test_ready_anchor_still_requires_current_front(policy):
 p=policy;p._select_view_turn(frame(),np.zeros(3),.8);p.recovery.issue(frame(),[0,.2])
 p.target.latest_observation=dict(completeness_basis='associated_faucet_anchor',complete_view=True,metric_ready=True,time_s=100.)
 p.target.fix=dict(time_s=100.);p.target.confirmed_window_s=100.;p.target.association_diagnostics=dict(reason='stopped_faucet_pair_committed')
 assert not p._execute_action(frame(),np.zeros(3),True).any()
 assert p.recovery.active is not None

def test_ready_pair_and_front_finish_same_episode(policy,monkeypatch):
 p=policy;p._select_view_turn(frame(),np.zeros(3),.8);p.recovery.issue(frame(),[0,.2])
 p.target.latest_observation=dict(completeness_basis='associated_faucet_anchor',complete_view=True,metric_ready=True,time_s=100.)
 p.target.fix=dict(time_s=100.);p.target.confirmed_window_s=100.;p.target.association_diagnostics=dict(reason='stopped_faucet_pair_committed')
 monkeypatch.setattr(p.local_edge,'ready',lambda stamp:True)
 assert not p._execute_action(frame(),np.zeros(3),True).any() and p.recovery.active is None

def test_original_operation_deadline_remains(policy):
 p=policy;p._select_view_turn(frame(),np.zeros(3),.8);p.recovery.issue(frame(),[0,.2])
 assert not p._execute_action(frame(241,124.),np.zeros(3),True).any()
 assert p.recovery.events[-1]['reason']=='recovery_timed_out'
