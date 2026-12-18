"""Regression for the real 0.06-radian zero-motion loop and bounded stops."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from femto_dev.stage2_bearings import TargetBearingMemory
from rgbd_v2.policy import DepthV2Policy

PROFILE=Path(__import__('femto_dev.stage2_nav3d',fromlist=['x']).__file__).resolve().parents[1]/'config/femto_depth_v2_semantic_inspection_v1.json'


class Graph:
    anchor_id=0
    correction=0.
    def source_pose(self,anchor,pose):return np.asarray(pose)+[0.,0.,self.correction]


def world(monkeypatch,sign=1):
    config=load_nav3d(PROFILE);config['mapping']['extent_m']=4.
    p=DepthV2Policy(config,'board');p.stage=2;p.grid.time=.5;p.grid.free_at[:]=.5
    p.grid.current_pose=np.zeros(3);p.checker.anchor=np.zeros(3)
    graph=Graph();p.odometry=graph
    p.target_bearings=TargetBearingMemory(config,p.adapter,graph)
    # Only a 0.06-radian prefix has the required predicted observability.
    # Body sweep, native lease and every brake still use the real checker.
    model=SimpleNamespace(available=True,settings={'minimum_support':1.},
        path_support=lambda pose,commands:float(sum(abs(c[1])*t for c,t in commands)<=.060001))
    monkeypatch.setattr(p,'_localization_view_model',lambda:model)
    rgb=np.zeros((720,1280,3),np.uint8);mask=np.zeros((720,1280),bool)
    mask[220:240,:150] = sign>0;mask[220:240,-150:] = sign<0
    for stamp,sequence in [(0.,0),(.5,5)]:
        p.target_bearings.observe(SimpleNamespace(rgb=rgb,time_s=stamp,sequence=sequence),
            np.zeros(3),[dict(mask=mask,score=.9)])
    p.native_frame=SimpleNamespace(time_s=.5,sequence=5)
    return p,graph


@pytest.mark.parametrize('sign',[1,-1])
def test_real_small_prefix_is_not_already_arrived_and_issues_checked_turn(monkeypatch,sign):
    p,_=world(monkeypatch,sign);frame=SimpleNamespace(time_s=.5,sequence=5)
    result=p._semantic_search_guidance(frame,np.zeros(3),True)
    assert result['role']=='semantic_support_heading'
    assert p.semantic_search_state['mode']=='turn'
    assert p.semantic_search_state['turn_angle_rad']==pytest.approx(sign*.06)
    assert p.semantic_search_state['turn_tolerance_rad']==pytest.approx(.015)
    command=Nav3DPolicy._travel(p,frame,np.zeros(3),True)
    assert command[0]==0 and 0<sign*command[1]<=.25
    assert p._lease_safe(np.zeros(3),np.zeros(2),command)
    assert not p.target.complete_anchor


def test_measured_turn_is_required_before_stop_observation(monkeypatch):
    p,_=world(monkeypatch);p._semantic_search_guidance(SimpleNamespace(time_s=.5,sequence=5),np.zeros(3),True)
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.6,sequence=6),np.array([0.,0.,.02]),True)['role']=='semantic_support_heading'
    assert p._semantic_search_guidance(SimpleNamespace(time_s=1.,sequence=10),np.array([0.,0.,.046]),False)==dict(hold=True)
    assert p.semantic_search_state['mode']=='hold'
    p._semantic_search_guidance(SimpleNamespace(time_s=1.1,sequence=11),np.array([0.,0.,.046]),False)
    assert p.semantic_search_state['until'] is None and not p.semantic_search_state['observed_sequences']


def test_graph_correction_is_not_measured_turn_progress(monkeypatch):
    p,graph=world(monkeypatch);p._semantic_search_guidance(SimpleNamespace(time_s=.5,sequence=5),np.zeros(3),True)
    graph.correction=.3
    result=p._semantic_search_guidance(SimpleNamespace(time_s=.6,sequence=6),np.array([0.,0.,.3]),True)
    assert result['role']=='semantic_support_heading' and p.semantic_search_state['mode']=='turn'


def test_live_obstacle_still_vetoes_selected_short_turn(monkeypatch):
    p,_=world(monkeypatch);frame=SimpleNamespace(time_s=.5,sequence=5)
    p._semantic_search_guidance(frame,np.zeros(3),True)
    p.grid.occupied[:]=True;p.grid.hit_z[:]=.2;p.grid.revision+=1
    called=[];monkeypatch.setattr(p,'_begin_observation',lambda *a,**kw:called.append(a[4]) or np.zeros(2))
    command=Nav3DPolicy._travel(p,frame,np.zeros(3),True)
    assert not command.any() and called==['semantic_heading_needs_measured_evidence']


def test_same_view_failure_cannot_repeat_with_new_frames(monkeypatch):
    p,_=world(monkeypatch)
    state=dict(purpose='inspect_current_cropped_target',anchor_id=0,turn_start_pose=[0.,0.,0.])
    p._finish_semantic_inspection(state,np.zeros(3));p._finish_semantic_inspection(state,np.zeros(3))
    assert p.semantic_inspection_retry['without_view_gain']==2
    monkeypatch.setattr(p.target_bearings,'request',lambda *a:pytest.fail('Same view requested again'))
    monkeypatch.setattr(p.semantic_search_memory,'choose',lambda *a:None)
    monkeypatch.setattr(p,'_choose_support_task',lambda *a:None)
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.6,sequence=6),np.zeros(3),True) is None


def test_actual_new_angle_is_useful_view_even_before_target_anchor(monkeypatch):
    p,_=world(monkeypatch)
    state=dict(purpose='inspect_current_cropped_target',anchor_id=0,turn_start_pose=[0.,0.,0.])
    p._finish_semantic_inspection(state,np.array([0.,0.,.046]))
    assert p.semantic_inspection_retry is None and not p.target.complete_anchor


@pytest.mark.parametrize('new_pose',[[.081,0.,0.],[0.,0.,.251]])
def test_new_measured_view_reenables_bounded_inspection(monkeypatch,new_pose):
    p,_=world(monkeypatch)
    p.semantic_inspection_retry=dict(anchor_id=0,pose=[0.,0.,0.],without_view_gain=2)
    assert not p._semantic_inspection_retry_allowed(np.zeros(3))
    assert p._semantic_inspection_retry_allowed(np.asarray(new_pose))
    assert p.semantic_inspection_retry is None


def timer(monkeypatch):
    p,_=world(monkeypatch);p.terminal=False;p.status='waiting';p.view=None
    p.zero_since=0.;p._last_zero_timing_s=7.8
    return p


def test_fresh_bounded_hold_pauses_only_its_actual_duration(monkeypatch):
    p=timer(monkeypatch)
    p.semantic_search_state=dict(mode='hold',started=7.8,until=9.,hold_s=1.2,observed_sequences=[])
    for sequence in range(79,90):
        frame=SimpleNamespace(time_s=sequence/10,sequence=sequence)
        p.semantic_search_state['observed_sequences'].append(sequence)
        p._update_zero_progress_timeout(frame,np.zeros(2),True)
        assert not p.terminal
    assert p.zero_since==pytest.approx(1.1)
    p.semantic_search_state=None
    p._update_zero_progress_timeout(SimpleNamespace(time_s=9.11,sequence=91),np.zeros(2),True)
    assert p.terminal and p.status=='nav3d_no_certified_progress'


@pytest.mark.parametrize('kind',['expired','stale_frame','unbounded_deadline','turn','tracking_lost','total_budget'])
def test_unproductive_or_untrusted_state_cannot_pause_zero_timer(monkeypatch,kind):
    p=timer(monkeypatch);frame=SimpleNamespace(time_s=8.,sequence=80)
    p.semantic_search_state=dict(mode='hold',started=7.8,until=9.,hold_s=1.2,observed_sequences=[80])
    if kind=='expired':p.semantic_search_state['until']=7.9
    if kind=='stale_frame':p.semantic_search_state['observed_sequences']=[79]
    if kind=='unbounded_deadline':p.semantic_search_state['until']=100.
    if kind=='turn':p.semantic_search_state['mode']='turn'
    if kind=='total_budget':p.view_total_s=45.
    p._update_zero_progress_timeout(frame,np.zeros(2),kind!='tracking_lost')
    assert p.terminal and p.zero_since==0.


def test_legacy_profile_and_original_time_threshold_are_unchanged(monkeypatch):
    p=timer(monkeypatch);p.settings.pop('semantic_inspection_progress')
    p.semantic_search_state=dict(mode='hold',started=7.8,until=9.,hold_s=1.2,observed_sequences=[80])
    p._update_zero_progress_timeout(SimpleNamespace(time_s=8.,sequence=80),np.zeros(2),True)
    assert p.terminal and p.settings['zero_command_timeout_s']==8.


@pytest.mark.parametrize('limit',['one_view','total'])
def test_repaired_inspection_cannot_extend_original_observation_budgets(monkeypatch,limit):
    p,_=world(monkeypatch)
    p._semantic_search_guidance(SimpleNamespace(time_s=.5,sequence=5),np.zeros(3),True)
    if limit=='one_view':stamp=24.6
    else:p.view_total_s=44.;stamp=1.6
    assert p._semantic_search_guidance(SimpleNamespace(time_s=stamp,sequence=246),np.zeros(3),True)==dict(hold=True)
    assert p.semantic_search_state is None
    if limit=='total':assert p.stage2_failure=='nav3d_observation_total_budget_exhausted'
