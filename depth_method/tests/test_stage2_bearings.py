"""Partial RGB detections request measured turns; they never make 3D goals."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from femto_dev.stage2_bearings import TargetBearingMemory
from femto_dev.navigation import NativeAdapter


class Graph:
    anchor_id=0
    correction=0.
    def source_pose(self,anchor,pose):return np.asarray(pose)+[0.,0.,self.correction]


def setup(side='left'):
    c=load_nav3d();c['mapping']['extent_m']=4.
    graph=Graph();memory=TargetBearingMemory(c,NativeAdapter(c),graph)
    rgb=np.zeros((720,1280,3),np.uint8);mask=np.zeros((720,1280),bool)
    mask[220:240,:150] = side=='left'
    mask[220:240,1130:] = side=='right'
    return c,graph,memory,rgb,[dict(mask=mask,score=.9)]


def observe(memory,rgb,detections,stamp,sequence):
    memory.observe(SimpleNamespace(rgb=rgb,time_s=stamp,sequence=sequence),np.zeros(3),detections)


def test_stable_left_and_right_crops_request_opposite_bounded_turns_without_translation():
    for side,sign in [('left',1),('right',-1)]:
        c,g,m,rgb,d=setup(side)
        observe(m,rgb,d,0.,0);assert m.request(0.,np.zeros(3)) is None
        observe(m,rgb,d,.5,5);r=m.request(.5,np.zeros(3))
        assert r and sign*r['goal'][2]>0 and abs(r['goal'][2])<=.65
        assert np.array_equal(r['goal'][:2],[0.,0.])
        assert not r['translation_authority'] and not r['target_confirmed'] and not r['free_space_authority']


def test_crop_request_expires_and_same_source_cannot_be_replayed_as_new_observations():
    c,g,m,rgb,d=setup();observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    r=m.request(.5,np.zeros(3));m.attempted(r,.5)
    assert m.request(.6,np.zeros(3)) is None
    assert m.request(2.,np.zeros(3)) is None
    observe(m,rgb,d,.7,5)
    assert len(m.observations)==2


def test_bearing_reexpresses_with_its_source_anchor_after_graph_correction():
    c,g,m,rgb,d=setup();observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    before=m.current_yaw(m.observations[-1]);g.correction=.3
    assert abs(m.current_yaw(m.observations[-1])-before-.3)<1e-10
    r=m.request(.5,np.array([0.,0.,.3]))
    assert np.isclose(r['goal'][2]-.3,.65)


def test_full_image_or_vertical_crop_is_not_a_horizontal_crop_turn_request():
    c,g,m,rgb,d=setup();d[0]['mask'][:]=False;d[0]['mask'][:30,500:700]=True
    observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    assert m.request(.5,np.zeros(3)) is None
    d[0]['mask'][220:240,:]=True
    observe(m,rgb,d,1.,10)
    assert m.request(1.,np.zeros(3)) is None


def test_partial_target_guidance_executes_only_a_measured_pure_turn(monkeypatch):
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board');p.stage=2
    p.target_bearings=m;observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    p.grid.time=.5;p.grid.free_at[:]=.5;p.grid.revision+=1
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    command=p._travel(SimpleNamespace(time_s=.5,sequence=5),np.zeros(3),True)
    assert command[0]==0 and command[1]>0
    assert p.semantic_search_state['purpose']=='inspect_current_cropped_target'
    assert p.semantic_search_state['instance_id'] is None
    assert p.target.fix is None and not p.target.complete_anchor and p.stage==2


def test_partial_target_never_bypasses_native_gate_or_remaining_view_budget(monkeypatch):
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board');p.stage=2;p.target_bearings=m
    observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:False)
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True) is None
    assert p.semantic_search_state is None and p.view_count==0
    p.target_bearings.next_attempt_s=-1.;p.view_total_s=44.5
    monkeypatch.setattr(p,'_gate',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Budget-infeasible turn searched')))
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),False) is None
    assert p.view_count==0


def test_stable_partial_target_first_brakes_and_never_extends_observation_budget():
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board');p.stage=2;p.target_bearings=m
    observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    result=p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),False)
    assert result==dict(hold=True) and p.view_count==0 and p.view_total_s==0.


def test_crop_can_use_a_separately_certified_short_turn_and_reobserve(monkeypatch):
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board');p.stage=2;p.target_bearings=m
    observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:t<=.5)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    result=p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True)
    assert np.isclose(result['goal'][2],.12)
    state=p.semantic_search_state
    assert state['partial_bearing_prefix'] and state['ultimate_bearing_goal_yaw']>.6
    assert p.target.fix is None and p.view_count==1


def test_generic_position_goal_can_bridge_a_rejected_long_turn_with_a_native_certified_prefix(monkeypatch):
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board')
    pose=np.array([.4957936610918913,.23319379555237185,-1.0861143189528246])
    goal=np.array([.6413375970135112,.2226506074324698,-.33154261860140966])
    calls=[]
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    def gate(q,command,duration):
        calls.append((command.copy(),duration));return command[0]==0 and abs(command[1])<=.25
    monkeypatch.setattr(p,'_gate',gate)
    command=p._certified_incremental_prefix(pose,goal)
    assert command[0]==0 and command[1]==.25
    assert calls and all(duration==.4 for _,duration in calls)
    assert not p.settings['reverse_allowed'] and not p.settings['unknown_traversable']


def test_short_turn_bridge_cannot_bypass_native_braking_or_predicted_localization_support(monkeypatch):
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board')
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p,'_gate',lambda *a,**kw:False)
    assert p._certified_incremental_prefix(np.zeros(3),np.array([0.,1.,0.])) is None
    model=SimpleNamespace(available=True,settings=dict(minimum_support=.6),path_support=lambda *a:.5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:model)
    monkeypatch.setattr(p,'_gate',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Unsupported turn was gated')))
    assert p._certified_incremental_prefix(np.zeros(3),np.array([0.,1.,0.])) is None
