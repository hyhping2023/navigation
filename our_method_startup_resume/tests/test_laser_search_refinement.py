"""Counterexamples: foreground range lock and nonrotatable search endpoints."""
from pathlib import Path
from types import SimpleNamespace
import copy
import math

import numpy as np
import pytest

from rgbnav.active_search import ActiveSearch
from rgbnav.clearance_recovery import RecoveryChecker
from rgbnav.contracts import load_config
from rgbnav.practical_navigator import PracticalNavigator
from test_practical_motion import free_grid, geometry


def config():
    return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


@pytest.mark.parametrize('kind',['obstacle','unknown'])
def test_selected_search_points_allow_every_heading_without_erasing_obstacles(kind):
    c=config();grid=free_grid(c)
    indices=np.indices(grid.seen.shape).transpose(1,2,0);xy=grid.xy(indices)
    wall=xy[:,:,0]>.95
    if kind=='obstacle':grid.log_odds[wall]=4.
    else:grid.seen[wall]=0.
    before={name:getattr(grid,name).copy() for name in grid.FIELDS}
    search=ActiveSearch(c);goals=search.goals(grid,np.zeros(3),0.)
    assert len(goals) and search.last_info['rotation_required_at_transit_endpoint']
    for goal in goals:
        poses=np.tile(goal[:3],(121,1));poses[:,2]+=np.linspace(-math.pi,math.pi,121)
        assert RecoveryChecker(grid).batch_poses(poses,require_known=True).all()
    assert all(np.array_equal(value,getattr(grid,name)) for name,value in before.items())


def test_new_metric_fix_retires_a_foreground_parking_reference_only_once():
    c=config();nav=PracticalNavigator(c);nav.laser_support_installed=True
    nav.axis_anchor=dict(center_xy=np.array([1.5,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.)
    nav.parking=True;nav.goal=np.array([1.,0.,0.]);nav.practical_phase='verify';nav.station_phase='observe'
    target=SimpleNamespace(center=np.array([3.5,0.,.9]),object_position_verified=True,support_front=lambda g,t:None)
    nav.refresh_laser_support(SimpleNamespace(),target,1.)
    assert nav.axis_anchor is None and nav.goal is None and not nav.parking
    assert nav.practical_phase=='travel' and nav.retired_support_hypotheses==1
    nav.refresh_laser_support(SimpleNamespace(),target,1.1)
    assert nav.retired_support_hypotheses==1 and nav.practical_geometry_replans==1


def search_navigator(monkeypatch):
    c=config();grid=free_grid(c);nav=PracticalNavigator(c)
    nav.scan_complete=True;nav.practical_phase='travel';nav.station_phase='travel';nav.plan_complete=True
    nav.goal_role='search';nav.goal=np.array([.8,0.,0.]);nav.path_se2=np.array([[0.,0.,0.],[.8,0.,0.]])
    nav.follower.cursor=1
    monkeypatch.setattr(nav,'refresh_geometry',lambda *args:None)
    target=SimpleNamespace(center=None,confirmed=lambda t:False,pursuit=lambda t:None)
    return c,grid,nav,target


def test_reached_search_waypoint_observes_instead_of_immediately_chasing_another_goal(monkeypatch):
    c,grid,nav,target=search_navigator(monkeypatch);pose=np.array([.8,0.,0.])
    first=nav.step(grid,geometry(c,pose,0.),target,0.)
    assert first['reason']=='begin_reserved_search_waypoint_survey' and first['command_vw']==[0.,0.]
    second=nav.step(grid,geometry(c,pose,.1),target,.1)
    assert second['command_vw'][0]==0. and second['command_vw'][1]>0.
    assert nav.search_survey_count==1 and not second['terminal'] and not second['failure']


def test_first_target_hint_interrupts_search_observation(monkeypatch):
    c,grid,nav,target=search_navigator(monkeypatch);pose=np.array([.8,0.,0.])
    nav.step(grid,geometry(c,pose,0.),target,0.)
    target.pursuit=lambda t:dict(center_xyz=np.array([2.,0.,1.]))
    result=nav.step(grid,geometry(c,pose,.1),target,.1)
    assert result['reason']=='target_hint_interrupts_waypoint_survey'
    assert nav.practical_phase=='travel' and not result['terminal']


def test_old_search_goal_remains_excluded_after_its_observation(monkeypatch):
    c,grid,nav,target=search_navigator(monkeypatch);pose=np.array([.8,0.,0.])
    nav.step(grid,geometry(c,pose,0.),target,0.)
    goals=nav.search.goals(grid,np.zeros(3),1.)
    assert len(goals) and all(np.linalg.norm(goal[:2]-pose[:2])>=.30 for goal in goals)
