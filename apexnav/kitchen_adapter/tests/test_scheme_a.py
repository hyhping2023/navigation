"""Failure regressions for direction commitment, coherent arrival and recovery."""
from dataclasses import replace
import math

import numpy as np
import pytest

from kitchen_adapter.actions import TokenController
from kitchen_adapter.contracts import Action, Plan, load_config
from kitchen_adapter.tests.test_adapter import geometry


def controller(**overrides):
    config = load_config()['execution'].copy()
    config.update(overrides)
    return TokenController(config)


def route(points=((0.,0.),(1.,0.)), **options):
    return Plan(np.array(points,dtype=float),'explore',clearance_forward_m=.5,
                clearance_backward_m=.5,rotation_safe=True,**options)


def test_backward_alignment_does_not_flip_with_clearance_flicker():
    c=controller();p=route(((0.,0.),(-1.,0.)))
    turns=[]
    for i in range(20):
        p=replace(p,clearance_backward_m=.5 if i%2==0 else 0.)
        action,_=c.decide(p,geometry(yaw=.5),i*.1,False)
        turns.append(action)
    assert set(turns)=={Action.TURN_RIGHT}
    assert c.reverse is True


def test_forward_alignment_holds_turn_across_pi_wrap_noise():
    c=controller();p=replace(route(((0.,0.),(-1.,0.))),clearance_backward_m=0.)
    actions=[c.decide(p,geometry(yaw=yaw),i*.1,False)[0] for i,yaw in enumerate((.01,-.01,.02,-.02))]
    assert len(set(actions))==1


def test_recovery_planning_uses_fresh_same_frame_perception():
    from kitchen_adapter.contracts import Observation
    from kitchen_adapter.policy import NavigationPolicy
    class GeometryProvider:
        def reset(self):pass
        def step(self,observation):return geometry()
    class Perception:
        def reset(self):pass
        def step(self,rgb,category):
            self.calls=getattr(self,'calls',0)+1
            return [],.2
    class Planner:
        def reset(self):pass
        def step(self,*arguments,**options):
            self.options=options
            return route()
    perception=Perception();planner=Planner()
    policy=NavigationPolicy(load_config(),GeometryProvider(),perception,planner)
    policy.reset('sink')
    rgb=np.zeros((480,640,3),np.uint8)
    policy.step(Observation(rgb,0.,Action.PAUSE))
    policy.controller.recovery_request={'release_path':True,'avoid_frontier_xy':None,'reason':'fixture'}
    output=policy.step(Observation(rgb,.1,Action.PAUSE))
    assert perception.calls==2
    assert planner.options['recovery']['release_path']
    assert output['controller_state'] and output['oracle_used_for_control'] is False


def test_committed_reverse_never_bypasses_new_safety_obstruction():
    c=controller();p=route(((0.,0.),(-1.,0.)))
    assert c.decide(p,geometry(),0.,False)[0]==Action.BACKWARD
    action,reason=c.decide(replace(p,clearance_backward_m=0.),geometry(),.1,False)
    assert (action,reason)==(Action.PAUSE,'translation_blocked')
    assert c.reverse is True


def test_direction_reselected_when_planner_invalidates_path():
    c=controller();p=route(((0.,0.),(-1.,0.)),path_version=1)
    c.decide(p,geometry(yaw=.5),0.,False)
    changed=replace(p,path_xy=np.array([[0.,0.],[1.,0.]]),path_version=2)
    assert c.decide(changed,geometry(yaw=.5),.1,False)[0]==Action.TURN_RIGHT
    assert c.reverse is False


def test_waypoint_held_under_small_plan_point_jitter():
    c=controller();p=route(((0.,0.),(.2,.02),(1.,0.)),path_version=1)
    c.decide(p,geometry(),0.,False)
    waypoint=c.waypoint.copy()
    jitter=replace(p,path_xy=np.array([[0.,0.],[.2,.025],[1.,0.]]))
    c.decide(jitter,geometry(),.1,False)
    assert np.array_equal(c.waypoint,waypoint)


def test_waypoint_released_when_safe_prefix_is_truncated():
    c=controller();p=route(((0.,0.),(.2,0.),(1.,0.)),path_version=1)
    c.decide(p,geometry(),0.,False)
    changed=replace(p,path_xy=np.array([[0.,0.],[.08,0.]]),path_version=2,path_complete=False)
    c.decide(changed,geometry(),.1,False)
    assert c.waypoint[0]==pytest.approx(.08)


def test_current_endpoint_replaces_old_arrival_lock_and_resets_confirmation():
    c=controller()
    p=Plan(np.array([[0.,0.]]),'target',np.array([1.,0.]),0.,True,.5,.5,True,path_version=1)
    assert c.decide(p,geometry(),0.,True,1)[0]==Action.PAUSE
    p=replace(p,path_xy=np.array([[.12,0.]]),path_version=2)
    assert c.decide(p,geometry(x=.12),.5,True,2)[0]==Action.PAUSE
    assert c.goal[0][0]==pytest.approx(.12)
    assert c.decide(p,geometry(x=.12),1.,True,3)[0]==Action.ARRIVE


def test_alignment_rotation_does_not_use_observation_scan_budget():
    c=controller();p=route(((0.,0.),(0.,1.)))
    c.decide(p,geometry(),0.,False)
    c.decide(p,geometry(yaw=.4),1.,False)
    assert c.scan_yaw==0.
    empty=Plan(np.empty((0,2)),'no_path',rotation_safe=True)
    c.decide(empty,geometry(yaw=.4),1.1,False)
    c.decide(empty,geometry(yaw=.8),2.1,False)
    assert c.scan_yaw==pytest.approx(.4)


def test_braked_scanning_does_not_charge_unexecuted_rotation():
    c=controller();p=Plan(np.empty((0,2)),'no_path',rotation_safe=True)
    c.decide(p,geometry(),0.,False)
    c.last_action=Action.PAUSE
    c.decide(p,geometry(yaw=.2),.1,False)
    assert c.scan_yaw==0.


def test_blocked_frontier_requests_reselection_without_blind_retreat():
    c=controller();p=route(((0.,0.),(.01,0.)))
    p=replace(p,clearance_backward_m=0.,rotation_safe=False)
    for t in (0.,1.,3.): action,reason=c.decide(p,geometry(),t,False)
    assert (action,reason)==(Action.PAUSE,'recovery_replan')
    request=c.pop_recovery_request()
    assert request['release_path'] and request['avoid_frontier_xy']==[.01,0.]
    assert c.pop_recovery_request() is None


def test_safe_retreat_is_bounded_and_replans_afterward():
    c=controller(recovery_scan_rad=0.)
    p=replace(route(),clearance_forward_m=0.,rotation_safe=False)
    for t in (0.,1.,3.): action,reason=c.decide(p,geometry(),t,False)
    assert (action,reason)==(Action.BACKWARD,'recovery_retreat')
    assert c.decide(p,geometry(x=-.13),3.8,False)==(Action.PAUSE,'recovery_replan')
    assert c.recovery_stage is None


def test_recovery_attempts_are_bounded_when_no_motion_is_safe():
    c=controller(max_recovery_attempts=2)
    p=Plan(np.empty((0,2)),'no_path',rotation_safe=False)
    for i in range(120):
        action,_=c.decide(p,geometry(),i*.1,False)
        assert action==Action.PAUSE
    assert c.recovery_attempts==2


def test_no_progress_recovery_survives_actuator_pause_tokens():
    c=controller(stall_recovery_seconds=1.,recovery_scan_rad=0.)
    p=replace(route(),clearance_backward_m=0.,rotation_safe=True)
    for i in range(36):
        c.last_action=Action.PAUSE if i%3==0 else Action.FORWARD
        c.decide(p,geometry(),i*.1,False)
    assert c.recovery_attempts>=1


def test_rotation_pose_jitter_does_not_fake_translation_progress():
    c=controller();p=replace(route(((0.,0.),(0.,1.))),clearance_backward_m=0.)
    for i in range(200):
        t=i*.1;c.last_action=Action.TURN_LEFT
        c.decide(p,geometry(x=.04*math.sin(t*2),y=.04*math.cos(t*2)),t,False)
    assert c.recovery_attempts>=1


def test_lost_tracking_requires_two_new_arrival_confirmations():
    c=controller();p=Plan(np.array([[0.,0.]]),'target',np.array([1.,0.]),0.,True,.5,.5,True)
    c.decide(p,geometry(),0.,True,1)
    c.decide(p,geometry(tracked=False),.1,True,2)
    assert c.decide(p,geometry(),.5,True,3)[0]==Action.PAUSE
    assert c.decide(p,geometry(),1.,True,4)[0]==Action.ARRIVE


@pytest.mark.parametrize('goal',[(.5,0.),(-.5,0.),(0.,.5)])
def test_kinematic_target_tracking_converges_without_turn_chatter(goal):
    c=controller();x=y=yaw=0.;turns=[]
    p=Plan(np.array([[0.,0.],goal]),'target',np.array(goal)+[1.,0.],0.,True,.5,.5,True,path_version=1)
    for i in range(600):
        action,_=c.decide(p,geometry(x,y,yaw),i*.1,True,i//5)
        if action==Action.ARRIVE:break
        if action in (Action.TURN_LEFT,Action.TURN_RIGHT):
            turns.append(action);yaw+=(.04 if action==Action.TURN_LEFT else -.04)
        elif action in (Action.FORWARD,Action.BACKWARD):
            step=.018 if action==Action.FORWARD else -.018
            x+=step*math.cos(yaw);y+=step*math.sin(yaw)
    assert action==Action.ARRIVE
    assert np.linalg.norm(np.array([x,y])-goal)<=.08
    assert abs(math.atan2(math.sin(yaw),math.cos(yaw)))<=.12
    assert sum(a!=b for a,b in zip(turns,turns[1:]))<=1
