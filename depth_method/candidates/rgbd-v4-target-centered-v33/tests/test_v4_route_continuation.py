"""Route reserve, stable destinations, and actual recovery continuation."""
import math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes
from rgbd_v3.trajectory import transit_command as old_command
from rgbd_v4.route_config import PROFILE,SETTINGS
from rgbd_v4.observation_config import PROFILE as OLD_PROFILE,SETTINGS as OLD_SETTINGS
from rgbd_v4.route_memory import RouteBudget,RoutePlanner,route_proof
from rgbd_v4.route_tracking import transit_command,RouteTracking
from rgbd_v4.route_policy import RoutePolicy

def frame(seq=1,stamp=100.):return SimpleNamespace(sequence=seq,time_s=stamp)

@pytest.fixture
def policy(monkeypatch):
 for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
 import rgbd_v4.route_policy as m
 p=RoutePolicy(load_nav3d(Path(m.__file__).parents[1]/'config/femto_depth_v4_target_centered_v23.json'),'sink')
 p.stage=2;p.phase='transit';p.grid.time=100.;p.grid.current_pose=np.zeros(3)
 p.grid.stable_free_at.fill(10.);p.grid.local_free_at.fill(-np.inf);p.grid.occupied.fill(False)
 p.checker.anchor=None;p.odometry.stationary_rotation=False;p.grid.revision+=1
 monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:pose)
 yield p;p.shutdown()

def routes():
 known=np.ones((200,200),bool);occ=np.zeros_like(known);occ[100,110]=True
 return ReservedRoutes(CircleMap(known,occ,[-5,-5],.05,.4377745608),.0175)

def graph():return SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p)

def test_same_numeric_profile():
 assert SETTINGS==OLD_SETTINGS and dict(PROFILE,revision=OLD_PROFILE['revision'])==OLD_PROFILE

def test_long_last_segment_tracks_route_before_endpoint():
 pose=np.array([.2,.03,0.]);path=np.array([[0.,0.],[2.,0.]])
 new,_=transit_command(pose,path,.04,endpoint_tolerance=.015,lookahead=.2)
 old,_=old_command(pose,path,.04,endpoint_tolerance=.015,lookahead=.2)
 assert new[1]<old[1]<0 and abs(new[1])>5*abs(old[1])

def test_near_endpoint_is_finite_and_stops_only_at_original_tolerance():
 path=np.array([[0.,0.],[1.,0.]])
 cmd,done=transit_command([.97,0.,0.],path,.04,endpoint_tolerance=.015,lookahead=.2)
 assert cmd[0]>0 and not done
 cmd,done=transit_command([.99,0.,0.],path,.04,endpoint_tolerance=.015,lookahead=.2)
 assert not cmd.any() and done

def test_finite_route_does_not_authorize_endpoint_overshoot():
 cmd,done=transit_command([1.03,0.,0.],[[0.,0.],[1.,0.]],endpoint_tolerance=.015)
 assert not cmd.any() and not done

def test_reverse_uses_same_route_and_keeps_original_permission(policy):
 p=policy;path=np.array([[0.,0.],[-.2,0.]])
 p.transit_path=path;p.transit_role='target'
 cmd,done=p._transit_command(np.zeros(3),path,.03,endpoint_tolerance=.015,lookahead=.2)
 assert cmd[0]<0 and not done and p._reverse_command_allowed(cmd)
 p.transit_path=path.copy();assert not p._reverse_command_allowed(cmd)

def test_existing_tracking_limit_is_used(policy):
 assert policy._route_deviation_limit()==policy.v3['transit_replan_deviation_m']==.012
 assert policy._planning_circle().reserve==pytest.approx(.0175)

def test_real_travel_branch_brakes_early_without_discarding_goal(policy,monkeypatch):
 p=policy;pose=np.array([0.,.02,0.]);p.grid.current_pose=pose
 p.transit_path=np.array([[0.,0.],[1.,0.]]);p.transit_role='target'
 marker=object();p.committed_staging=marker
 monkeypatch.setattr(p,'_target_available',lambda stamp:True)
 monkeypatch.setattr(p.target,'center',lambda:np.array([1.,0.,.8]))
 monkeypatch.setattr(p.target,'live',lambda *args:dict(valid=True,center_error=0.))
 cmd=p._travel(frame(),pose,True)
 assert not cmd.any() and p.transit_path is None and p.transit_brake_pending
 assert p.committed_staging is marker and p.recovery.attempts==0
 assert p.status=='v4_reconnect_route_from_current_pose'

def test_failure_record_uses_current_circle_not_previous_gate(policy):
 p=policy;p.transit_path=np.array([[0.,0.],[1.,0.]])
 p.transit_clearance_diagnostic={'old_certificate':True}
 p._transit_stop_replan('v4_current_motion_rejected')
 record=p.recovery.current_failures(p.odometry)[0]
 assert record['diagnostic']['current_map_revision']==p.grid.revision
 assert record['diagnostic']['previous_motion_certificate']=={'old_certificate':True}
 assert p.recovery.pending is not None and not p.recovery.failed

def test_old_destination_timer_never_grants_route():
 b=RouteBudget(SETTINGS);g=graph();path=np.array([[0.,0.],[1.,0.]])
 b.remember(g,np.zeros(3),path,1.,'circle_blocked',{})
 b.reject('circle_blocked',1.,np.zeros(3),path[-1],{})
 assert not b.blocked(path[-1],2.) and not b.blocked(path[-1],10000.)
 assert len(b.route_failures)==1 and b.failed==[]
 assert b.current_failures(g)[0]['time_s']==1.

def test_failed_segment_reanchors_with_map():
 b=RouteBudget(SETTINGS);g=graph()
 b.remember(g,np.array([1.,2.,0.]),np.array([[1.,2.],[2.,2.]]),1.,'blocked',{})
 g.source_pose=lambda a,p:np.array([2.,3.,math.pi/2])
 r=b.current_failures(g)[0]
 assert np.allclose(r['pose'],[2.,3.,math.pi/2]) and np.allclose(r['path'],[[2.,3.],[2.,4.]])

def test_goal_reset_clears_history_and_old_feedback_budget():
 b=RouteBudget(SETTINGS);b.remember(graph(),np.zeros(3),np.array([[0.,0.],[1.,0.]]),1.,'blocked',{})
 b.select('reobserve',frame());b.issue(frame(),[0.,.2]);b.observe_applied(frame(2,100.1),[0.,.1])
 b.reset();assert not b.route_failures and b.attempts==0 and b.active is None

def test_same_destination_can_use_fresh_certified_route():
 rr=routes();b=RouteBudget(SETTINGS);g=graph();path=np.array([[-1.,0.],[1.,0.]])
 b.remember(g,np.array([0.,.1,0.]),path,1.,'circle_blocked',{})
 b.reject('circle_blocked',1.,np.zeros(3),path[-1],{})
 route=RoutePlanner(rr,b,g,2.).plan(path[0],path[-1])
 assert route is not None and route_proof(rr,route)
 assert b.route_recheck['route_passed'] and not b.route_recheck['timer_used']
 assert b.route_recheck['failed_routes'][0]['time_s']==1.

def test_elapsed_time_cannot_approve_current_blocked_route():
 rr=routes();b=RouteBudget(SETTINGS);g=graph()
 for stamp in [1.,10000.]:
  assert RoutePlanner(rr,b,g,stamp).plan([0.,.1],[0.,.55]) is None
  assert not b.route_recheck['route_passed']

def test_low_clearance_connector_brakes_and_aligns():
 rr=routes();path=np.array([[0.,.047],[0.,-.013],[1.,-.013]])
 assert rr.base.clear(path[0]) and not rr.buffered.clear(path[0])
 t=RouteTracking(path,rr,dict(control_hz=30,position_tolerance_m=.012,alignment_yaw_rad=.02,realign_yaw_rad=.04))
 assert t.connector is not None
 cmd,_=t.command([0.,.047,0.],.04,rr,False);assert not cmd.any()
 cmd,_=t.command([0.,.047,0.],.04,rr,True);assert cmd[0]==0 and cmd[1]<0
 cmd,_=t.command([0.,.047,-math.pi/2],.04,rr,True);assert cmd[0]>0

def test_short_connector_cannot_be_skipped_by_lookahead():
 rr=routes();path=np.array([[0.,.047],[0.,-.013],[1.,-.013]])
 t=RouteTracking(path,rr,dict(control_hz=30,position_tolerance_m=.012,alignment_yaw_rad=.02,realign_yaw_rad=.04))
 cmd,_=t.command([0.,.047,0.],.04,rr,True,lookahead=.2,endpoint_tolerance=.015)
 assert cmd[0]==0 and cmd[1]<0
 assert not t.connector_complete

def test_connector_requires_actual_stop_before_releasing_tail():
 rr=routes();path=np.array([[0.,.047],[0.,-.013],[1.,-.013]])
 t=RouteTracking(path,rr,dict(control_hz=30,position_tolerance_m=.012,alignment_yaw_rad=.02,realign_yaw_rad=.04))
 cmd,done=t.command([0.,-.013,-math.pi/2],.04,rr,False)
 assert not cmd.any() and not done and not t.connector_complete
 cmd,done=t.command([0.,-.013,-math.pi/2],.04,rr,True)
 assert not cmd.any() and not done and t.connector_complete

@pytest.mark.parametrize('kind',['occupied','unknown','expired','dirty'])
def test_native_body_and_all_brakes_remain_binding(policy,kind):
 p=policy;i,j=p.grid.cells(np.array([[.1,.1]]))[0]
 if kind=='occupied':p.grid.occupied[i,j,0]=True
 elif kind=='unknown':p.grid.stable_free_at[i,j,:]=-np.inf
 elif kind=='expired':p.grid.stable_free_at[i,j,:]=-1000.
 else:p.grid.dirty_mask[i,j,:]=True
 p.grid.revision+=1
 assert not p._gate(np.zeros(3),np.array([0.,.1]))

def region():return dict(center=[1.,0.],yaw=0.,plan_id=1)

def test_recovery_selection_rejects_clear_endpoint_without_continuation(policy,monkeypatch):
 p=policy
 monkeypatch.setattr('rgbd_v4.route_policy.resolve',lambda p:region())
 monkeypatch.setattr(p,'_planning_circle',lambda:SimpleNamespace(plan=lambda a,b:None))
 assert not p._select_body_recovery(frame(),np.zeros(3)) and p.recovery.attempts==0

def test_recovery_checks_short_to_long_until_continuation_exists(policy,monkeypatch):
 p=policy;seen=[]
 monkeypatch.setattr('rgbd_v4.route_policy.resolve',lambda p:region())
 def plan(a,b):
  seen.append(np.array(a));return np.array([a[:2],b]) if a[0]<=-.045+1e-9 else None
 monkeypatch.setattr(p,'_planning_circle',lambda:SimpleNamespace(plan=plan))
 assert p._select_body_recovery(frame(),np.zeros(3))
 assert p.recovery.active['path'][-1,0]==pytest.approx(-.045)
 assert p.recovery.attempts==0 and len(seen)==5

def setup_action(p,monkeypatch):
 monkeypatch.setattr('rgbd_v4.route_policy.resolve',lambda p:region())
 monkeypatch.setattr(p,'_planning_circle',lambda:SimpleNamespace(plan=lambda a,b:np.array([a[:2],b])))
 assert p._select_body_recovery(frame(),np.zeros(3))

def test_recovery_finishes_with_current_continuation_after_stop(policy,monkeypatch):
 p=policy;setup_action(p,monkeypatch)
 p.recovery.issue(frame(),[-.03,0.]);p.recovery.observe_applied(frame(2,100.1),[-.03,0.])
 p._execute_action(frame(3,100.2),np.zeros(3),False)
 assert p.recovery.active is not None
 p._execute_action(frame(4,100.3),np.zeros(3),True)
 assert p.recovery.active is None and p.recovery.attempts==1
 assert p.transit_role=='target' and np.allclose(p.transit_path[-1],[1.,0.])
 assert p.recovery.continuation['actual_continuation_confirmed']
 assert p.status=='v23_recovery_route_ready'

def test_recovery_does_not_call_clear_pose_success_when_tail_blocked(policy,monkeypatch):
 p=policy;setup_action(p,monkeypatch)
 monkeypatch.setattr(p,'_planning_circle',lambda:SimpleNamespace(plan=lambda a,b:None))
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda cmd:False)
 p._execute_action(frame(2,100.1),np.zeros(3),True)
 assert p.recovery.active is not None and not p.recovery.continuation['actual_continuation_confirmed']

def test_recovery_rejects_changed_formal_destination(policy,monkeypatch):
 p=policy;setup_action(p,monkeypatch)
 monkeypatch.setattr('rgbd_v4.route_policy.resolve',lambda p:dict(region(),plan_id=2))
 ready,path,_=p._body_continuation(frame(2,100.1),np.zeros(3),p.recovery.active)
 assert not ready and path is None

def test_recovery_still_charges_only_receiver_application(policy,monkeypatch):
 p=policy;setup_action(p,monkeypatch)
 p.recovery.issue(frame(),[-.03,0.]);assert p.recovery.attempts==0
 p.recovery.observe_applied(frame(2,100.1),[0.,0.]);assert p.recovery.attempts==0
 p.recovery.issue(frame(3,100.2),[-.03,0.]);p.recovery.observe_applied(frame(4,100.3),[-.03,0.])
 assert p.recovery.attempts==1

def test_budget_not_refunded_by_route_replan(policy,monkeypatch):
 p=policy;p.recovery.attempts=3
 assert not p._select_body_recovery(frame(),np.zeros(3))
 assert p.recovery.attempts==3

def test_view_episode_and_fresh_front_contract_remain(policy,monkeypatch):
 p=policy;p.target.latest_observation=dict(sequence=1,time_s=100.,complete_view=False,metric_ready=False)
 monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda cmd:False)
 assert p._select_view_turn(frame(),np.zeros(3),.8,require_heading=True)
 assert p._execute_action(frame(),np.zeros(3),True)[1]>0
 p.recovery.observe_applied(frame(2,100.1),[0.,.1])
 assert p._execute_action(frame(3,101.),np.array([0.,0.,.3]),True)[1]>0
 assert p.recovery.attempts==1
 p._finish_action(frame(4,102.),'test_end');p.stage=3
 assert not p._align(frame(5,102.1),np.zeros(3),True).any() and not p.terminal
