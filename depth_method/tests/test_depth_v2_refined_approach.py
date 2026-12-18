"""Acquire a reliable close centre before spending the remaining steering room."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import math,json
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_support_geometry import CurrentSupportGeometry
from femto_dev.stage2_target_extent import CurrentTargetExtent
from rgbd_v2.staged_approach import StagedApproach,configure
from rgbd_v2.policy import DepthV2Policy
from rgbdnav.planning import advance,wrap
from test_depth_v2_sink_precision import confirmed_extent,fix,measured,precision_fixture
from test_depth_v2_staged_approach import policy_fixture
PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v8.json'

def guarded_observer():
 e,pose,d=confirmed_extent();c=load_nav3d(PROFILE)
 o=CurrentSupportGeometry(c,e.adapter,e.slam);o.extent=e
 o.source=dict(measured(1.3),anchor_id=0,source_pose=pose,time_s=17.5,sequence=175,pose_budget=.01,consistent_observations=20)
 o.now=17.5;o.budget=.01
 return o,e,pose,d

def test_expired_refined_center_cannot_be_replaced_by_the_known_biased_raw_center():
 o,e,pose,d=guarded_observer();old=deepcopy(fix())
 assert o.planning_geometry(old) is None
 raw=o.association_geometry(old)
 assert raw is not None and raw['sequence']==175 and raw['target_extent'] is None
 assert old['center'][1]==0. and e.source['time_s']==pytest.approx(2.4)


def test_association_remains_available_to_reacquire_an_expired_center_without_a_cycle():
 from test_depth_v2_sink_precision import observe
 o,e,pose,d=guarded_observer()
 for seq in (176,178,180):
  # The visible extent collector sees the outer plane independently of stale centre state.
  o.now=seq*.1;f=fix();f.update(sequence=seq,time_s=seq*.1)
  support=o.association_geometry(f);support.update(time_s=seq*.1-.1,sequence=seq-1)
  e.observe(SimpleNamespace(sequence=seq,time_s=seq*.1,rgb=np.zeros((32,32,3))),pose,f,'sink',True,[d],support,.01)
 o.now=18.;o.source.update(time_s=18.,sequence=180)
 result=o.planning_geometry(fix())
 assert result is not None and result['target_extent']['sequence']==180
 assert result['target_extent']['center'][1]==pytest.approx(.1)
 assert not result['semantic_confirmation_refreshed'] and not result['free_space_authority']


def acquisition_fixture(gap=.5,heading=0.,known_extent=False,fresh=True):
 s,p,pose=policy_fixture();c=load_nav3d(PROFILE);p.config=c;p.settings=c['development']['stage2_navigation'];s.settings=p.settings['depth_v2']['staged_approach']
 p.category='sink';p.stage=3;p.target.confirmed=lambda now:True
 front=max(b['center'][0]+b['size'][0]/2 for b in c['robot']['collision_boxes_base'])
 pose=np.array([.5,0.,heading]);plane=dict(surface=np.array([pose[0]+front+gap,0.,.8]),normal=np.array([-1.,0.]),time_s=2.9 if fresh else 1.,sequence=29)
 p.target.current_support=SimpleNamespace(planning_geometry=lambda f:dict(plane,target_extent=None),
     association_geometry=lambda f:plane,extent=SimpleNamespace(source={} if known_extent else None))
 p.docking_candidates.assess=lambda *args:(dict(status='certified_endpoint'),np.array([1.,0.,0.]))
 s.entered=2.;s.epoch=1;s.hold=[(20,2.),(22,2.2),(24,2.4)]
 calls=[];p._gate=lambda q,u:calls.append(u.copy()) or True
 return s,p,pose,calls,SimpleNamespace(time_s=3.,sequence=30)


def test_initial_extent_acquisition_uses_only_a_bounded_certified_observation_prefix():
 s,p,pose,calls,f=acquisition_fixture()
 u=s.align(p,f,pose,True)
 assert np.array_equal(u,[.03,0.]) and len(calls)==1
 assert p.status=='depth_v2_precision_extent_acquisition_advance'
 assert not p.action_audit['planning_goal_route_certified'] and p.action_audit['extent_acquisition']
 assert s.last['precision_extent_ready'] is False and s.last['extent_acquisition_gap_m']==pytest.approx(.5)

@pytest.mark.parametrize('kind',['near','wrong_heading','known_but_expired','stale_outer','stale_semantic','sweep_rejected'])
def test_extent_acquisition_cannot_consume_room_or_bypass_current_evidence(kind):
 s,p,pose,calls,f=acquisition_fixture(gap=.405 if kind=='near' else .5,
     heading=.1 if kind=='wrong_heading' else 0.,known_extent=kind=='known_but_expired',fresh=kind!='stale_outer')
 if kind=='stale_semantic':p.target.confirmed=lambda now:False
 if kind=='sweep_rejected':p._gate=lambda *args:False
 u=s.align(p,f,pose,True)
 assert u[0]==0. and p.status!='depth_v2_precision_extent_acquisition_advance'
 assert not p.terminal


def test_ready_extent_returns_to_existing_fresh_semantic_precision(monkeypatch):
 from femto_dev.close_approach import CloseApproachPolicy
 s,p,pose,calls,f=acquisition_fixture();p.target.current_support.planning_geometry=lambda fix:dict(sequence=29,observation_age_s=.1,target_extent={'sequence':29})
 called=[];monkeypatch.setattr(CloseApproachPolicy,'_align',lambda *args:called.append(True) or np.zeros(2))
 s.align(p,f,pose,True)
 assert called==[True] and s.last['precision_extent_ready']


def test_late_lateral_correction_converges_before_running_out_of_forward_distance():
 p,calls=precision_fixture();c=load_nav3d(PROFILE);p.settings=c['development']['stage2_navigation'];p.close['longitudinal_tolerance_m']=.008;p.close['yaw_tolerance_rad']=.012
 pose=np.zeros(3);goal=np.array([.16,.1,0.])
 for _ in range(700):
  u=DepthV2Policy._precision(p,pose,goal)
  assert 0<=u[0]<=.03 and abs(u[1])<=.2
  pose=advance(pose,u,.1)
  if abs(pose[0]-.16)<=.008 and abs(pose[1]-.1)<=.025 and abs(wrap(pose[2]))<=.012:break
 assert abs(pose[0]-.16)<=.008 and abs(pose[1]-.1)<=.025 and abs(wrap(pose[2]))<=.012
 assert len(calls)>10


def test_source_correction_rotates_before_advancing_with_large_heading_error():
 p,calls=precision_fixture();p.settings=load_nav3d(PROFILE)['development']['stage2_navigation']
 u=DepthV2Policy._precision(p,np.zeros(3),np.array([.2,.1,0.]))
 assert u[0]==0. and 0<u[1]<=.2 and len(calls)==1

@pytest.mark.parametrize('key,value',[('minimum_acquisition_gap_m',.1),('maximum_heading_offset_rad',1.5),
    ('forward_heading_error_rad',.4),('block_raw_center_fallback',False),('motion_authority',True)])
def test_refinement_contract_preserves_observation_room_and_all_motion_limits(key,value):
 c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['refined_target_approach'][key]=value
 with pytest.raises(ValueError):configure(c)
