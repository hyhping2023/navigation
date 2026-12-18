"""A laser wall behind an RGB target cannot pull a docking goal through it."""
from pathlib import Path
from types import SimpleNamespace
import copy
import json

import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.target_depth import support_center_from_target,refine_target_tangent
from test_practical_motion import free_grid


PROJECT=Path(__file__).parents[1]
def config():return load_config(PROJECT/'config/method_r16_final.json')


def test_background_plane_only_supplies_orientation_not_a_farther_target():
    c=config();point=np.array([2.,0.]);normal=np.array([-1.,0.])
    center,proof=support_center_from_target(point,normal,-2.3,dict(uncertainty_m=.18),c)
    assert center==pytest.approx(point) and proof['depth_guard_active']
    assert proof['depth_guard_offset_m']==pytest.approx(.3)
    assert proof['minimum_target_standoff_m']==pytest.approx(.68)
    # A genuinely nearer cabinet front remains an eligible support surface.
    center,proof=support_center_from_target(point,normal,-1.8,dict(uncertainty_m=.18),c)
    assert center==pytest.approx([1.8,0.]) and not proof['depth_guard_active']
    center,proof=support_center_from_target(point,normal,-2.08,dict(uncertainty_m=.18),c)
    assert center==pytest.approx([2.08,0.]) and not proof['depth_guard_active']


def test_even_a_cached_background_axis_cannot_place_goal_inside_rgb_standoff():
    c=config();nav=PracticalNavigator(c);grid=free_grid(c)
    nav.depth_guard_floor=.68;nav.depth_guard_target_xy=np.array([2.,0.])
    front=dict(center_xy=np.array([2.3,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.)
    goals=nav.goal_candidates(grid,np.zeros(3),front)
    assert len(goals) and np.all((goals[:,:2]-[2.,0.])@[-1.,0.]>=.68-1e-8)
    nav.depth_guard_floor=2.
    assert nav.goal_candidates(grid,np.zeros(3),front).shape==(0,4)


def test_guard_retires_a_background_axis_once_without_repeated_small_replans():
    c=config();nav=PracticalNavigator(c);nav.precision_quality_good=True
    nav.practical_phase='travel';nav.parking=True;nav.goal=np.array([1.8,0.,0.])
    old=dict(center_xy=np.array([2.3,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.,geometry_ready=True)
    front=dict(old,center_xy=np.array([2.,0.]),center_source='SAM_depth_center_with_C1_orientation_only',
        depth_guard_active=True,minimum_target_standoff_m=.68)
    nav.axis_anchor=copy.deepcopy(old);nav.laser_support_installed=True;nav.verified_range_seen=True
    target=SimpleNamespace(confirmed=lambda t:True,center=np.array([2.,0.,.8]),object_position_verified=True,
        support_front=lambda *args:copy.deepcopy(front))
    for stamp in (1.,1.1):nav.refresh_laser_support(None,target,stamp)
    assert nav.depth_guard_axis_installed and nav.goal is None
    assert nav.axis_anchor['center_xy']==pytest.approx([2.,0.])
    assert nav.practical_geometry_replans==1 and nav.depth_guard_floor==.68
    for stamp in (2.,2.1):nav.refresh_laser_support(None,target,stamp)
    assert nav.practical_geometry_replans==1


@pytest.mark.parametrize('age,visible,retained',[(.5,True,True),(4.,True,False),(.5,False,False)])
def test_reused_orientation_keeps_old_scan_time_and_requires_current_target(age,visible,retained):
    c=config();nav=PracticalNavigator(c);nav.depth_guard_axis_installed=True
    nav.latest_geometry=dict(center_xy=np.array([2.,0.]),range_sensor_time_s=1.)
    target=SimpleNamespace(support_front=lambda *args:None,object_position_verified=True,
        visual_last_seen=1.+age if visible else -1.,center=np.array([2.,0.,.8]))
    nav.verified_range_seen=True;nav.refresh_laser_support(None,target,1.+age)
    assert (nav.latest_geometry is not None)==retained
    if retained:
        assert nav.latest_geometry['range_sensor_time_s']==1.
        assert nav.latest_geometry['orientation_reused_from_C1']


def test_original_stove_collision_frame_does_not_project_target_to_back_wall():
    path=PROJECT/'tests/fixtures/recorded_maps/target_background/predictions.jsonl'
    if not path.exists():pytest.skip('Original committed physical counterexample unavailable')
    row=next(json.loads(line) for line in path.read_text().splitlines() if json.loads(line)['time_s']==45.2)
    front=row['controller_state']['support_boundary_front'];normal=np.asarray(front['normal_xy'])
    point=np.asarray(row['target_state']['center_xyz'][:2]);offset=normal@np.asarray(front['center_xy'])
    center,proof=support_center_from_target(point,normal,offset,row['target_state']['target_depth'],config())
    assert proof['depth_guard_active'] and proof['depth_guard_offset_m']>.25
    assert center==pytest.approx(point)


def test_lateral_refinement_does_not_move_target_depth_toward_background_wall():
    proof=dict(baseline_m=.8,condition=40.,residual_median_m=.01)
    point=np.array([2.,.2]);normal=np.array([-1.,0.])
    refined,accepted=refine_target_tangent(point,normal,[2.2,0.],proof,.2)
    assert accepted and refined==pytest.approx([2.,0.])
    assert normal@refined==normal@point


@pytest.mark.parametrize('kind',['degenerate_geometry','inconsistent_range'])
def test_unreliable_bearings_cannot_override_depth_target(kind):
    proof=dict(baseline_m=.8,condition=40.,residual_median_m=.01);xy=[2.2,0.]
    if kind=='degenerate_geometry':proof['condition']=900.
    else:xy=[1.,1.]
    refined,accepted=refine_target_tangent([2.,.2],[-1.,0.],xy,proof,.2)
    assert not accepted and refined==pytest.approx([2.,.2])
