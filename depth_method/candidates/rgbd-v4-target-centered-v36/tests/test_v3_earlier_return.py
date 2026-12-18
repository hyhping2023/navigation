"""Earlier executed return points, explicit connectors and clearance speed."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from test_v3_transit_clearance import wall
from rgbd_v3.return_trace import TravelHistory,ReturnPlan,select_return
from rgbd_v3.trajectory import DockPlan,entry_curve
from rgbd_v3.transit_following import ClearanceConnector,speed_cap
import rgbd_v3.return_trace as module


def example():
    slam=SimpleNamespace(anchor_id=0,source_pose=lambda a,q:np.asarray(q).copy())
    history=TravelHistory()
    for i,y in enumerate([-.3,-.2,-.1,0.]):history.record(slam,[0,y,math.pi/2],i,i,True)
    history.freeze(slam,[0,0,math.pi/2],4.,4)
    entry=DockPlan.make(0,[0,0,math.pi/2],[0,0,math.pi/2],entry_curve([0,0,math.pi/2],[0,.1,math.pi/2]),10,5.)
    settings=dict(minimum_circle_extra_m=.08,minimum_lookback_m=.05,maximum_lookback_m=.5,maximum_total_exit_m=.8,rectangle_tracking_margin_m=.015)
    return history,entry,slam,settings


def test_return_selects_nearest_earlier_roomy_executed_pose(monkeypatch):
    h,e,s,cfg=example();monkeypatch.setattr(module,'path_clear',lambda *a:True)
    result,d=select_return(h,e,s,wall(),None,cfg)
    path,end=result.current(s)
    assert isinstance(result,ReturnPlan) and d['wider_return_selected']
    assert np.allclose(end,[0,-.1,math.pi/2]) and d['return_source_sequence']==2
    assert d['total_exit_length_m']==pytest.approx(.2) and len(result.identifier)==64
    assert np.allclose(path[-1],e.poses[-1])


def test_current_obstacle_vetoes_previously_executed_return(monkeypatch):
    h,e,s,cfg=example();monkeypatch.setattr(module,'path_clear',lambda *a:False)
    result,d=select_return(h,e,s,wall(),None,cfg)
    assert result is e and not d['wider_return_selected']


def test_original_circle_route_required_even_if_rectangle_passes(monkeypatch):
    h,e,s,cfg=example();c=wall();monkeypatch.setattr(c,'segment',lambda *a:False)
    monkeypatch.setattr(module,'path_clear',lambda *a:True)
    result,d=select_return(h,e,s,c,None,cfg)
    assert result is e


def test_exit_length_bound_is_not_expanded(monkeypatch):
    h,e,s,cfg=example();cfg['maximum_total_exit_m']=.15
    monkeypatch.setattr(module,'path_clear',lambda *a:True)
    assert select_return(h,e,s,wall(),None,cfg)[0] is e


def test_frozen_history_cannot_consume_future_motion():
    h,e,s,cfg=example();n=len(h.frozen)
    h.record(s,[1,1,0],10.,10,True)
    assert len(h.frozen)==n and h.frozen[-1]['time_s']==4.


def test_new_target_clears_travel_history(policy):
    policy.travel_history.record(policy.odometry,np.zeros(3),1.,1,True)
    policy._complete_exit()
    assert policy.travel_history.records==[] and policy.travel_history.frozen is None


def test_return_reanchors_each_source_without_changing_authority(monkeypatch):
    h,e,s,cfg=example();monkeypatch.setattr(module,'path_clear',lambda *a:True)
    result,d=select_return(h,e,s,wall(),None,cfg);identifier=result.identifier
    s.source_pose=lambda a,q:np.asarray(q)+np.array([1.,2.,0.])
    path,end=result.current(s)
    assert np.allclose(end,[1.,1.9,math.pi/2]) and result.identifier==identifier
    assert np.allclose(path[-1,:2],e.poses[-1,:2]+[1,2])


def test_history_end_must_match_the_committed_entry(monkeypatch):
    h,e,s,cfg=example();h.frozen[-1]['pose'][0]=.05
    monkeypatch.setattr(module,'path_clear',lambda *a:True)
    result,d=select_return(h,e,s,wall(),None,cfg)
    assert result is e and d['reason']=='entry_and_history_anchor_disagree'


def test_missing_history_retains_original_entry_exit():
    h,e,s,cfg=example();h.clear()
    result,d=select_return(h,e,s,wall(),None,cfg)
    assert result is e and d['reason']=='no_executed_transit_tail'


@pytest.mark.parametrize('clearance,expected',[(.02,.04),(.039,.04),(.04,.08),(.079,.08),(.08,.15),(.2,.15)])
def test_speed_falls_before_the_boundary(clearance,expected,policy):
    assert speed_cap(clearance,.15,policy.v3['clearance_following'])==expected


def test_connector_brakes_before_pivot_and_aligns_before_translation(policy):
    cfg=policy.v3['clearance_following'];c=ClearanceConnector([.12,0],cfg);pose=np.array([0.,0.,.19])
    assert not c.command(pose,False,.008,.0175)[0].any()
    cmd,done=c.command(pose,True,.008,.0175)
    assert cmd[0]==0 and cmd[1]<0 and not done
    cmd,_=c.command(pose,False,.008,.0175)
    assert cmd[0]==0 and cmd[1]<0
    cmd,_=c.command(np.zeros(3),False,.008,.0175)
    assert not cmd.any()
    cmd,_=c.command(np.zeros(3),True,.008,.0175)
    assert 0<cmd[0]<=.04 and cmd[1]==0


def test_connector_finishes_at_roomy_end_only_after_stopping(policy):
    c=ClearanceConnector([.12,0],policy.v3['clearance_following'])
    assert not c.command([.115,0,0],False,.03,.0175)[1]
    assert c.command([.115,0,0],True,.03,.0175)[1]
    assert not c.command([.115,0,0],True,.01,.0175)[1]


def test_connector_realigns_after_lateral_heading_error(policy):
    c=ClearanceConnector([.12,0],policy.v3['clearance_following']);c.phase='advance'
    cmd,done=c.command([.02,0,.1],False,.01,.0175)
    assert not cmd.any() and c.phase=='brake' and not done
