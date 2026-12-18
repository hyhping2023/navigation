import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.curvature_map import ArcChecker

from rgbnav.waypoint_navigator import TargetTurnSpace,WaypointNavigator,RotationPocket
spec2=importlib.util.spec_from_file_location('curvature_helpers',str(Path(__file__).parents[1]/'tests/test_curvature.py'))
helpers=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(helpers)

@pytest.fixture
def config():
    c=load_config();c['waypoints'].update(rotation_mode='target_sweep',recheck_heading_reserve_rad=.08,
        arrival_tolerance_m=.04,stopping_reserve_m=.05)
    return c

def test_needed_turn_can_fit_where_full_circle_cannot(config):
    g=helpers.open_grid(config);g.log_odds[tuple(g.cells([0.,.45]))]=3.
    assert not RotationPocket(g).clear([0.,0.])
    assert TargetTurnSpace(g).clear([0.,0.,0.],0.)

def test_needed_turn_checks_mid_sweep_corners(config):
    g=helpers.open_grid(config);g.log_odds[tuple(g.cells([.36,.05]))]=3.
    assert ArcChecker(g).pose([0.,0.],0.)[0]
    assert ArcChecker(g).pose([0.,0.],np.pi/2)[0]
    assert not TargetTurnSpace(g).clear([0.,0.,0.],np.pi/2,reserve=False)

def test_needed_turn_checks_unknown_and_stopping_reserve(config):
    g=helpers.open_grid(config);g.seen[tuple(g.cells([.38,.33]))]=0.
    assert not TargetTurnSpace(g).clear([0.,0.,0.],0.)

def test_visited_station_cannot_be_selected_without_final_range(config,monkeypatch):
    g=helpers.open_grid(config);nav=WaypointNavigator(config);nav.visited_stations=[(1.,np.zeros(2))]
    monkeypatch.setattr(nav,'standing_goals',lambda *a,**kw:np.array([[.05,0.,0.,0.],[.4,0.,0.,0.]]))
    goals=[]
    def planner(grid,pose,selected):goals.extend(selected);return np.empty((0,3)),False,{},None
    monkeypatch.setattr(nav.planner,'plan',planner)
    nav.replan(g,np.zeros(3),helpers.target(config),2.)
    assert len(goals)==1 and goals[0][0]==pytest.approx(.4)

def test_final_range_allows_fresh_confirmation_at_current_station(config,monkeypatch):
    g=helpers.open_grid(config);nav=WaypointNavigator(config);nav.visited_stations=[(1.,np.zeros(2))]
    memory=helpers.near_target(config);memory.last_seen=2.;memory.center_samples.append((2.,np.array([.8,0.,.8])))
    monkeypatch.setattr(nav,'standing_goals',lambda *a,**kw:np.array([[.05,0.,0.,0.]]))
    goals=[]
    def planner(grid,pose,selected):goals.extend(selected);return np.empty((0,3)),False,{},None
    monkeypatch.setattr(nav.planner,'plan',planner)
    nav.replan(g,np.zeros(3),memory,2.)
    assert len(goals)==1

def test_actual_turn_blockage_stops_before_rotation(config,monkeypatch):
    g=helpers.open_grid(config);g.log_odds[tuple(g.cells([0.,.45]))]=3.
    nav=WaypointNavigator(config);nav.scan_complete=True;nav.mode='approach';nav.station_phase='travel'
    nav.plan_start=np.zeros(3);nav.goal=np.zeros(3);nav.station_heading=np.pi/2
    nav.path_se2=np.array([[0.,0.,0.]])
    calls=[];monkeypatch.setattr(nav,'replan',lambda *a,**kw:calls.append(True))
    result=nav.step(g,helpers.geo(config),helpers.near_target(config,bearing=np.pi/2),1.)
    assert calls and result['command_vw']==[0.,0.] and not result['terminal']

def test_stopping_reserve_covers_arrival_tolerance(config):
    config['waypoints']['stopping_reserve_m']=.03
    with pytest.raises(ValueError,match='Stopping reserve'):WaypointNavigator(config)

def test_scan_keeps_observing_if_only_final_heading_fits(config,monkeypatch):
    g=helpers.open_grid(config);nav=WaypointNavigator(config)
    monkeypatch.setattr(nav,'standing_goals',lambda *a,**kw:np.array([[1.,0.,0.,0.]]))
    monkeypatch.setattr(nav.planner,'plan',lambda *a:(np.empty((0,3)),False,{},None))
    result=nav.step(g,helpers.geo(config),helpers.target(config),1.)
    assert not nav.scan_complete and result['reason']=='initial_panorama'

def test_scan_can_end_for_reachable_station_with_reserved_turn(config,monkeypatch):
    g=helpers.open_grid(config);nav=WaypointNavigator(config)
    monkeypatch.setattr(nav,'standing_goals',lambda *a,**kw:np.array([[.4,0.,0.,0.]]))
    monkeypatch.setattr(nav.planner,'plan',lambda *a:(np.array([[0.,0.,0.],[.4,0.,0.]]),True,{},np.array([.4,0.,0.])))
    result=nav.step(g,helpers.geo(config),helpers.target(config),1.)
    assert nav.scan_complete and nav.station_reserved and result['controller_state']['station_id']==1
