"""Regression cases for v21's clipped accessory / split observation deadlock."""
import copy,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.observation_policy import ObservationPolicy
from rgbd_v4.workarea_view import WorkareaViewTrack
from rgbd_v4.observation_config import PROFILE,SETTINGS
from rgbd_v4.unified_config import PROFILE as PARENT_PROFILE,SETTINGS as PARENT_SETTINGS


def frame(seq=1,stamp=100.):return SimpleNamespace(sequence=seq,time_s=stamp)

@pytest.fixture
def policy(monkeypatch):
 for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
 import rgbd_v4.observation_policy as m
 c=load_nav3d(Path(m.__file__).parents[1]/'config/femto_depth_v4_target_centered_v22.json')
 p=ObservationPolicy(c,'board');p.stage=2;p.phase='transit';p.grid.time=100.;p.grid.current_pose=np.zeros(3)
 p.grid.stable_free_at.fill(10.);p.grid.local_free_at.fill(-np.inf);p.grid.occupied.fill(False);p.checker.anchor=None
 p.odometry.stationary_rotation=False;p.grid.revision+=1
 monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:pose)
 yield p;p.shutdown()

def observation(complete=False,metric=False,seq=1,stamp=100.):
 return dict(sequence=seq,time_s=stamp,complete_view=complete,metric_ready=metric,crop=dict(left=not complete,right=False,top=False,bottom=False))


def test_same_numeric_configuration():
 assert SETTINGS==PARENT_SETTINGS
 assert dict(PROFILE,revision=PARENT_PROFILE['revision'])==PARENT_PROFILE


def test_one_observation_continues_beyond_old_micro_turn(policy,monkeypatch):
 p=policy;p.target.latest_observation=observation();p._select_view_turn(frame(),np.zeros(3),.8,require_heading=True)
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda cmd:False)
 for seq,yaw in enumerate([0.,.16,.32,.48,.64],1):
  f=frame(seq,100.+seq*.5);p.recovery.observe_applied(f,[0.,.1]);p.target.latest_observation['time_s']=f.time_s
  cmd=p._execute_action(f,np.array([0.,0.,yaw]),yaw==0.)
  assert cmd[1]>0 and p.recovery.active['id']==1
 assert p.recovery.attempts==1


def test_restored_image_waits_for_committed_heading(policy,monkeypatch):
 p=policy;p.target.latest_observation=observation(True,True)
 p._select_view_turn(frame(),np.zeros(3),.8,require_heading=True)
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda cmd:False)
 assert p._execute_action(frame(),np.array([0.,0.,.4]),True)[1]>0
 assert p.recovery.active is not None


def test_recovered_view_brakes_before_finishing(policy):
 p=policy;p.target.latest_observation=observation(True,True)
 p._select_view_turn(frame(),np.zeros(3),.8)
 p.recovery.issue(frame(),[0.,.2]);p.recovery.observe_applied(frame(2,100.1),[0.,.1])
 assert not p._execute_action(frame(2,100.1),np.zeros(3),False).any()
 assert p.recovery.active is not None
 assert not p._execute_action(frame(3,100.2),np.zeros(3),True).any()
 assert p.recovery.active is None and p.recovery.attempts==1
 assert p.recovery.events[-1]['reason']=='observation_view_restored'

@pytest.mark.parametrize('kind',['cropped','no_depth','stale','future','missing'])
def test_heading_reached_is_not_view_recovery(policy,kind):
 p=policy;p.target.latest_observation=observation(True,True)
 if kind=='cropped':p.target.latest_observation['complete_view']=False
 if kind=='no_depth':p.target.latest_observation['metric_ready']=False
 if kind=='stale':p.target.latest_observation['time_s']=90.
 if kind=='future':p.target.latest_observation['time_s']=200.
 if kind=='missing':p.target.latest_observation=None
 p._select_view_turn(frame(),np.zeros(3),.8)
 assert not p._execute_action(frame(),np.array([0.,0.,.8]),True).any()
 assert p.recovery.active is not None
 assert not p._execute_action(frame(30,100.+p.op['staging_observe_s']),np.array([0.,0.,.8]),True).any()
 assert p.recovery.events[-1]['reason']=='observation_view_unresolved'


def test_continuous_episode_keeps_original_local_time_bound(policy,monkeypatch):
 p=policy;p.target.latest_observation=observation();p._select_view_turn(frame(),np.zeros(3),.8)
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda c:False)
 assert p._execute_action(frame(),np.zeros(3),True)[1]>0
 assert not p._execute_action(frame(241,124.),np.zeros(3),True).any()
 assert p.recovery.events[-1]['reason']=='recovery_timed_out'

@pytest.mark.parametrize('denial',['pivot','body'])
def test_denied_episode_never_charges(policy,monkeypatch,denial):
 p=policy;p.target.latest_observation=observation();p._select_view_turn(frame(),np.zeros(3),.8)
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda c:denial=='pivot')
 if denial=='body':monkeypatch.setattr(p,'_gate',lambda *args:False)
 for i in range(4):assert not p._execute_action(frame(i+1,100.+i),np.zeros(3),True).any()
 assert p.recovery.attempts==0 and p.recovery.active['issued_s'] is None


def test_observation_episode_respects_three_actual_attempts(policy):
 p=policy
 for i in range(3):
  assert p._select_view_turn(frame(i*2+1,100.+i),np.zeros(3),.8)
  p.recovery.issue(frame(i*2+1,100.+i),[0.,.2]);p.recovery.observe_applied(frame(i*2+2,100.1+i),[0.,.1])
  p._finish_action(frame(i*2+2,100.1+i),'observation_view_unresolved')
 assert p.recovery.attempts==3 and not p._select_view_turn(frame(8,104.),np.zeros(3),.8)


def test_graph_corrects_observation_heading(policy,monkeypatch):
 p=policy;p.target.latest_observation=observation();p._select_view_turn(frame(),np.zeros(3),.8)
 monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:np.array([0.,0.,-.5]))
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda cmd:False)
 assert p._execute_action(frame(),np.array([0.,0.,.5]),True)[1]<0


def test_pending_observation_cannot_fall_through_into_xy_replan(policy,monkeypatch):
 p=policy;p.recovery.reject('missing_front',100.,np.zeros(3),None,{})
 def forbid(*args):raise AssertionError('replanned during recovery cooldown')
 monkeypatch.setattr(p,'_select_dock',forbid);monkeypatch.setattr(p,'_select_exploration',forbid)
 assert not p._travel(frame(2,100.2),np.zeros(3),True).any()
 assert p.status=='v22_wait_for_reobserve' and p.recovery.pending is not None


def test_position_heading_handover_retains_observation_state(policy,monkeypatch):
 p=policy;p.staging_orientation=dict(started_s=100.,observe_since_s=None)
 p.target.latest_observation=observation();p.target.fix={'sequence':1}
 monkeypatch.setattr(p.target,'bearing_yaw',lambda:.8)
 monkeypatch.setattr('rgbd_v4.observation_policy.resolve',lambda owner:dict(yaw=.8))
 assert not p._orient_staging(frame(),np.zeros(3),True).any()
 assert p.staging_orientation is not None and p.recovery.active['kind']=='view_turn'
 assert p.recovery.active['relative_yaw']==pytest.approx(.8)


def test_stale_front_may_seek_heading_but_cannot_authorize_entry(policy,monkeypatch):
 p=policy;p.staging_orientation=dict(started_s=100.,observe_since_s=None)
 p.target.latest_observation=observation(True,True)
 monkeypatch.setattr('rgbd_v4.observation_policy.resolve',lambda owner:dict(yaw=.8))
 assert not p._orient_staging(frame(),np.zeros(3),True).any()
 assert p.stage==2 and p.recovery.active['require_heading']
 assert p.recovery.active['relative_yaw']==pytest.approx(.8)


def test_stale_front_still_cannot_arrive(policy):
 p=policy;p.stage=3;p.phase='entry_turn'
 assert not p._align(frame(),np.zeros(3),True).any()
 assert not p.arrival_result['eligible'] and not p.terminal


def test_rgb_without_depth_still_leaves_exploration_available(policy):
 p=policy;p.target.latest_observation=observation(True,False)
 assert p._observe_current_view(frame(),np.zeros(3),True) is None
 assert p.recovery.attempts==0


def masks():
 m=np.zeros((200,400),bool);m[90:110,:110]=True;m[60:140,100:320]=True
 return m

def classify(p,m):return p.target._prepare_observation(m,SimpleNamespace(rgb=np.zeros((*m.shape,3))),np.zeros(3))[0]


def test_cropped_handle_cannot_bootstrap_metric_geometry(policy):
 d=classify(policy,masks())
 assert d['workarea_complete'] and not d['raw_complete_view'] and not d['complete_view']

@pytest.mark.parametrize('coverage',['absent','offscreen','narrow','valid'])
def test_workarea_needs_complete_ancestor_coverage(policy,monkeypatch,coverage):
 p=policy;t=p.target;t.full_instance_extent={'sequence':10};t.view_extent=t.full_instance_extent
 expected={'available':False} if coverage=='absent' else dict(available=True,fits=coverage!='offscreen',horizontal_bounds_fraction=[.1,.9] if coverage=='narrow' else [.25,.8])
 monkeypatch.setattr('rgbd_v4.workarea_view.predicted_extent',lambda *args:expected)
 d=classify(p,masks())
 assert d['complete_view']==(coverage=='valid')
 assert t.view_extent is t.full_instance_extent

@pytest.mark.parametrize('side',['left','right','top','bottom'])
def test_actual_workarea_boundary_still_rejected(policy,monkeypatch,side):
 m=np.zeros((200,400),bool);m[60:140,100:320]=True
 if side=='left':m[60:140,:100]=True
 if side=='right':m[60:140,320:]=True
 if side=='top':m[:60,100:320]=True
 if side=='bottom':m[140:,100:320]=True
 policy.target.full_instance_extent={};policy.target.view_extent={}
 monkeypatch.setattr('rgbd_v4.workarea_view.predicted_extent',lambda *args:dict(available=True,fits=True,horizontal_bounds_fraction=[.25,.8]))
 assert not classify(policy,m)['complete_view']


def test_unclipped_workarea_uses_same_bounds_for_metric_and_visibility(policy):
 m=masks();m[:,:80]=False
 d,working=policy.target._prepare_observation(m,SimpleNamespace(rgb=np.zeros((*m.shape,3))),np.zeros(3))
 from rgbd_v4.target import mask_bounds
 assert d['complete_view'] and d['bounds']==mask_bounds(working)['bounds'] and d['raw_bounds']!=d['bounds']

@pytest.mark.parametrize('kind',['occupied','unknown','expired','dirty'])
def test_original_body_gate_remains_binding(policy,kind):
 p=policy;ij=p.grid.cells(np.array([[.1,.1]]))[0];i,j=ij
 if kind=='occupied':p.grid.occupied[i,j,0]=True
 elif kind=='unknown':p.grid.stable_free_at[i,j,:]=-np.inf
 elif kind=='expired':p.grid.stable_free_at[i,j,:]=-1000.
 else:p.grid.dirty_mask[i,j,:]=True
 p.grid.revision+=1
 assert not p._gate(np.zeros(3),np.array([0.,.1]))


def test_stopped_heading_phase_can_refresh_geometry_before_front_confirmation(policy,monkeypatch):
 p=policy;p.current_applied=np.zeros(2);p.staging_orientation=dict(started_s=99.,observe_since_s=None)
 seen=[]
 monkeypatch.setattr('rgbd_v4.observation_policy.TargetCenteredPolicy.update_semantics',lambda owner,f,pose:seen.append(owner.target.view_refresh_allowed_since_s))
 p.update_semantics(frame(),np.zeros(3))
 assert seen==[100.]
 p.staging_orientation['observe_since_s']=100.2
 p.update_semantics(frame(4,100.3),np.zeros(3))
 assert seen[-1]==100.2


def test_geometry_refresh_at_observation_position_releases_old_plan_not_position_phase(policy,monkeypatch):
 p=policy;p.current_applied=np.zeros(2);p.staging_orientation=dict(started_s=99.,observe_since_s=None)
 p.transit_path=np.array([[0.,0.],[.2,0.]])
 monkeypatch.setattr('rgbd_v4.observation_policy.TargetCenteredPolicy.update_semantics',lambda owner,f,pose:setattr(owner.target,'geometry_revision',1))
 p.update_semantics(frame(),np.zeros(3))
 assert p.transit_path is None and p.committed_staging is None and p.geometry_version==1
 assert p.staging_orientation==dict(started_s=100.,observe_since_s=None) and p.stage==2
