from types import SimpleNamespace
import numpy as np
from femto_dev.close_approach import load_close,CloseApproachPolicy
from femto_dev.three_stage import load_three_stage


def test_closer_goal_changes_board_distance_and_keeps_prior_and_other_stations():
    old=load_three_stage();new=load_close()
    assert old['development']['station_standoff_from_measured_surface_m']['board']==.45
    assert new['development']['station_standoff_from_measured_surface_m']['board']==.12
    assert new['development']['station_standoff_from_measured_surface_m']['sink']==old['development']['station_standoff_from_measured_surface_m']['sink']
    assert new['development']['three_stage']==old['development']['three_stage']


def test_close_precision_has_no_old_four_centimetre_deadband():
    p=CloseApproachPolicy(load_close(),'board');p.checker.anchor=np.zeros(3)
    command=p._precision(np.zeros(3),np.array([.03,0,0]))
    assert command is not None and 0<command[0]<=.03


def test_old_eight_centimetre_arrival_cannot_end_closer_task():
    p=CloseApproachPolicy(load_close(),'board');p.stage=3;p.checker.anchor=np.zeros(3)
    p.target=SimpleNamespace(confirmed=lambda t:True,fix={'sequence':1},goal=lambda:np.array([.06,0,0]))
    command=p._align(SimpleNamespace(time_s=0.),np.zeros(3),True)
    assert command[0]>0 and not p.terminal


def test_close_arrival_needs_tight_longitudinal_error_and_two_stopped_observations():
    p=CloseApproachPolicy(load_close(),'board');p.stage=3
    p.target=SimpleNamespace(confirmed=lambda t:True,fix={'sequence':1},goal=lambda:np.array([.015,0,0]))
    assert not p._align(SimpleNamespace(time_s=0.),np.zeros(3),True).any() and not p.terminal
    p.target.fix['sequence']=2
    assert not p._align(SimpleNamespace(time_s=.5),np.zeros(3),True).any() and p.terminal


def test_peek_selects_a_certified_turning_pose_without_expanding_start_prior():
    p=CloseApproachPolicy(load_close(),'board',peek_side=1);p.checker.anchor=np.zeros(3)
    waypoint=p.certified_peek_waypoint(np.zeros(3),np.array([0.,1.]))
    assert waypoint is not None and 0<waypoint[1]<=.06
    assert p.peek_pose_candidates[-1]['measured_map_or_fixed_prior_full_turn_certified']
    assert p.checker.grid.dev['cleared_start_radius_m']==.5 and not np.isfinite(p.grid.free_at).any()


def test_active_peek_does_not_fall_back_to_exploration_when_target_needs_reconfirmation(monkeypatch):
    p=CloseApproachPolicy(load_close(),'board',peek_side=1)
    p.target=SimpleNamespace(complete_anchor=False,fix=None);p.close_peek={'mode':'view'}
    called=[]
    monkeypatch.setattr(p,'_peek',lambda *args:called.append(True) or np.zeros(2))
    assert not p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True).any() and called==[True]
