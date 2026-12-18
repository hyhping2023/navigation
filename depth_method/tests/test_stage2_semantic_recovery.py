"""Task intent and a first RGB cue never acquire motion/geometry authority."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy
from test_stage2_bearings import setup, observe


def policy():
    config,graph,memory,rgb,detections=setup()
    p=Nav3DPolicy(config,'board');p.stage=2;p.target_bearings=memory
    return p,memory,rgb,detections


def test_one_horizontal_crop_brakes_without_lowering_two_frame_turn_requirement():
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    assert m.request(.1,np.zeros(3)) is None
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.1),np.zeros(3),False)==dict(hold=True)
    assert p.view_count==1 and p.semantic_search_state is None
    assert p.target.fix is None and not p.target.complete_anchor
    assert not any(p.bearing_confirmation_hold[k] for k in [
        'target_confirmed','translation_authority','rotation_authority','free_space_authority'])


def test_first_cue_deadline_is_not_renewed_by_new_unassociated_detections():
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    assert p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    started=p.bearing_confirmation_hold['started']
    observe(m,rgb,d,.9,9)
    assert p._pause_for_first_bearing(SimpleNamespace(time_s=.9),np.zeros(3),None)
    assert p.bearing_confirmation_hold['started']==started
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=1.11),np.zeros(3),None)
    assert p.bearing_confirmation_hold is None and np.isclose(p.view_total_s,1.01)
    assert p.last_bearing_confirmation_sequence==9
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=1.12),np.zeros(3),None)


def test_two_real_detections_release_pause_and_still_need_a_certified_turn(monkeypatch):
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.1),np.zeros(3),True)==dict(hold=True)
    observe(m,rgb,d,.5,5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:False)
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True) is None
    assert p.bearing_confirmation_hold is None and np.isclose(p.view_total_s,.4)
    assert p.semantic_search_state is None and p.view_count==1


def test_stable_cue_after_pause_can_request_only_a_separately_certified_turn(monkeypatch):
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    p._semantic_search_guidance(SimpleNamespace(time_s=.1),np.zeros(3),True)
    observe(m,rgb,d,.5,5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    result=p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True)
    assert result['role']=='semantic_support_heading' and np.array_equal(result['goal'][:2],[0.,0.])
    assert p.semantic_search_state['purpose']=='inspect_current_cropped_target'
    assert p.target.fix is None and not p.target.complete_anchor and p.view_count==2


def test_pause_respects_existing_total_and_count_budgets():
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    p.view_count=p.settings['views']['maximum_views']
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    p.view_count=0;p.view_total_s=44.8
    assert p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=.31),np.zeros(3),None)
    assert p.view_total_s>=45 and p.bearing_confirmation_hold is None


def test_full_or_expired_or_wrong_side_cue_does_not_pause():
    p,m,rgb,d=policy();d[0]['mask'][:]=False;d[0]['mask'][220:240,500:700]=True
    observe(m,rgb,d,0.,0)
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=2.),np.zeros(3),None)
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.array([0.,0.,2.]),None)


def test_a_completed_target_accounts_and_clears_the_pending_pause():
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    p._finish_bearing_confirmation_hold(SimpleNamespace(time_s=.4))
    assert p.bearing_confirmation_hold is None and np.isclose(p.view_total_s,.3)
    p._finish_bearing_confirmation_hold(SimpleNamespace(time_s=.8))
    assert np.isclose(p.view_total_s,.3)


def test_complete_target_handover_clears_pause_before_early_return(monkeypatch):
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    p.target.complete_anchor=True;p.target.fix=dict(time_s=.4)
    p.settings['docking']['joint_route_selection']=False
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:({'status':'certified_endpoint'},np.zeros(3)))
    monkeypatch.setattr(p,'_target_approach_goal',lambda *a:(np.zeros(3),True))
    monkeypatch.setattr(p.checker,'assess',lambda *a,**k:dict(valid=True))
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(complete=True))
    command=p._travel(SimpleNamespace(time_s=.4),np.zeros(3),True)
    assert np.array_equal(command,[0.,0.]) and p.stage==3
    assert p.bearing_confirmation_hold is None and np.isclose(p.view_total_s,.3)


def test_active_semantic_task_or_feature_off_does_not_start_another_pause():
    p,m,rgb,d=policy();observe(m,rgb,d,0.,0)
    p.semantic_search_state=dict(mode='advance')
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)
    p.semantic_search_state=None;p.settings['target_bearing_views']['first_detection_hold_s']=0.
    assert not p._pause_for_first_bearing(SimpleNamespace(time_s=.1),np.zeros(3),None)


def test_short_measured_prefix_selects_a_distant_task_without_false_waypoint_arrival(monkeypatch):
    p,m,rgb,d=policy();hint=dict(id=3,score=.9,inspections=0,cropped_left=False,cropped_right=False)
    center=np.array([2.,0.,.8])
    monkeypatch.setattr(p.semantic_search_memory,'candidates',lambda *a:[(1.,hint,center)])
    monkeypatch.setattr(p,'_support_departure_length',lambda *a:.025)
    result=p._semantic_search_guidance(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert result['role']=='semantic_support_approach' and np.isclose(result['goal'][0],.6)
    assert p.semantic_search_state['mode']=='advance'
    assert p.semantic_support_queries[0]['measured_prefix_m']==.025
    assert p.semantic_support_queries[0]['eligible'] and p.semantic_support_queries[0]['task_goal_is_hypothesis']
    assert not p.semantic_support_queries[0]['prediction_writes_free_map']
    assert p.semantic_support_queries[0]['executed_motion_still_requires_current_lease']
    assert p.target.fix is None and not p.target.complete_anchor


def test_zero_or_missing_measured_departure_never_selects_a_distant_support_task(monkeypatch):
    for length in [None,0.,.01]:
        p,m,rgb,d=policy();hint=dict(id=3,score=.9,inspections=0)
        monkeypatch.setattr(p.semantic_search_memory,'candidates',lambda *a:[(1.,hint,np.array([2.,0.,.8]))])
        monkeypatch.setattr(p,'_support_departure_length',lambda *a:length)
        assert p._choose_support_task(SimpleNamespace(time_s=1.),np.zeros(3)) is None
        assert not p.semantic_support_queries[0]['eligible']
