"""Joint facing and edge-normal constraints must not restart planning on jitter."""
from pathlib import Path
from types import SimpleNamespace
import copy
import math

import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.edge_alignment import EdgeAlignment
from rgbnav.practical_navigator import PracticalNavigator
from test_practical_motion import free_grid,geometry


PROJECT=Path(__file__).parents[1]
def config():return load_config(PROJECT/'config/method_r16_final.json')


def front(t=0.,heading=0.,**extra):
    result=dict(center_xy=np.array([1.,0.]),normal_xy=-np.array([math.cos(heading),math.sin(heading)]),
        heading_rad=heading,geometry_ready=True,range_sensor_time_s=t,last_seen_s=t,
        laser_plane_points=35,laser_plane_span_m=.5,laser_plane_rmse_m=.01,
        object_position_verified=True)
    result.update(extra);return result


def target(y=0.):
    return SimpleNamespace(center=np.array([1.,y,1.]),object_position_verified=True,
        position_kind='SAM_mask_depth_with_C1_localization',confirmed=lambda t:True,pursuit=lambda t:None,
        visual_last_seen=0.,last_seen=0.,bearing_error=lambda p,t:math.atan2(y-p[1],1.-p[0])-p[2])


def confirm(edge,obj):
    for t in (0.,.1,.2):edge.observe(front(t),obj,t,True,allow_revision=True)
    assert edge.front(.2) is not None
    edge.lock(edge.front(.2))


def fixture(monkeypatch,y=.04):
    c=config();g=free_grid(c);n=PracticalNavigator(c);obj=target(y)
    confirm(n.edge_alignment,obj);n.scan_complete=True;n.parking=True;n.plan_complete=True
    n.practical_phase=n.station_phase='travel';n.goal=np.array([.4,0.,0.])
    n.parking_front=n.edge_alignment.front(.2)
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:setattr(n,'latest_geometry',None))
    return c,g,n,obj


def test_one_scan_or_reprocessing_cannot_confirm_orientation():
    edge=EdgeAlignment(config());obj=target()
    for t in (0.,.05,.1):edge.observe(front(0.),obj,t,True,allow_revision=True)
    assert edge.front(.1) is None and len(edge.samples)==1


@pytest.mark.parametrize('change',[dict(laser_plane_span_m=.05),dict(laser_plane_rmse_m=.04),
    dict(laser_plane_points=5),dict(object_position_verified=False)])
def test_unverified_or_poor_edges_cannot_select_parking(change):
    edge=EdgeAlignment(config());obj=target();obj.object_position_verified=False
    for t in (0.,.1,.2):edge.observe(front(t,**change),obj,t,True,allow_revision=True)
    assert edge.front(.2) is None


def test_normal_jitter_keeps_selected_pose_and_original_scan_time():
    edge=EdgeAlignment(config());obj=target();confirm(edge,obj);original=edge.front(.2)
    for tick in range(3,31):
        t=tick/10
        assert not edge.observe(front(t,.015*math.sin(tick)),obj,t,True,allow_revision=True)
    assert edge.front(3.)['heading_rad']==original['heading_rad']
    assert edge.front(3.)['range_sensor_time_s']==.2 and edge.revisions==0
    assert edge.front(30.3) is None


def test_changed_face_requires_sustained_evidence_and_revises_at_most_once():
    edge=EdgeAlignment(config());obj=target();confirm(edge,obj);revised=0
    for tick in range(3,16):
        if edge.observe(front(tick/10,.3),obj,tick/10,True,allow_revision=True):
            revised+=1;edge.lock(edge.front(tick/10))
    assert revised==1
    for tick in range(16,36):
        assert not edge.observe(front(tick/10,.6),obj,tick/10,True,allow_revision=True)
    assert edge.locked['heading_rad']==pytest.approx(.3) and edge.revisions==1


def test_terminal_observations_cannot_reopen_selected_geometry():
    edge=EdgeAlignment(config());obj=target();confirm(edge,obj)
    for tick in range(3,20):assert not edge.observe(front(tick/10,.4),obj,tick/10,True,allow_revision=False)
    assert edge.front(1.9)['heading_rad']==pytest.approx(0.) and edge.revisions==0


def test_side_offset_cannot_capture_goal_just_because_euclidean_distance_is_small(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);n.time_s=.2;n.precision_quality_good=True;n._pose=np.array([.4,.06,0.])
    assert not n.close_enough_to_stop(obj)
    n._pose[1]=.02;assert n.close_enough_to_stop(obj)


def test_expired_selected_pose_cannot_fall_back_to_unqualified_live_edge(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);n.precision_quality_good=True;n.latest_geometry=front(31.)
    assert n.parking_geometry(obj,31.) is None


def test_final_turn_satisfies_both_edge_normal_and_visual_center_without_replanning(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);pose=np.array([.4,0.,1.]);velocity=np.zeros(2)
    delta=np.asarray(c['execution']['max_command_delta_per_control'])
    for tick in range(110):
        t=.2+tick/10;obj.visual_last_seen=t
        if n.station_detection_due(t):n.record_station_detection(t,1)
        result=n.step(g,geometry(c,pose,t),obj,t)
        assert result['command_vw'][0]==0.
        for _ in range(3):
            velocity+=np.clip(np.asarray(result['command_vw'])-velocity,-delta,delta)
            pose=advance(pose,velocity,1/30)
        if result['terminal'] or result.get('failure'):break
    assert result['terminal'] and not result.get('failure')
    assert abs(pose[2])<=c['edge_alignment']['heading_tolerance_rad']
    assert abs(obj.bearing_error(pose,t))<=c['edge_alignment']['visual_bearing_tolerance_rad']
    assert n.practical_replans==0 and n.edge_position_corrections==0 and n.practical_stop_count==1


def test_missing_current_images_still_cannot_complete_edge_alignment(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);obj.visual_last_seen=-100.;pose=np.array([.4,0.,0.])
    for tick in range(70):
        t=.2+tick/10;result=n.step(g,geometry(c,pose,t),obj,t)
        if result.get('failure'):break
    assert not result['terminal'] and result['failure']=='target_not_reacquired'


def test_one_forward_only_position_correction_preserves_edge_heading_and_depth(monkeypatch):
    c,g,n,obj=fixture(monkeypatch,y=.15);n._grid=g;n._pose=np.array([.4,0.,0.]);n.time_s=.3
    n.precision_quality_good=True;n.actuator_time=.3;n.actuator_velocity=np.zeros(2)
    selected=n.edge_alignment.front(.3);old_offset=float(selected['center_xy']@selected['normal_xy'])
    result=n.correct_edge_position(obj,selected,obj.bearing_error(n._pose,.3),.3)
    assert not result.get('failure') and n.edge_position_corrections==1
    new=n.edge_alignment.front(.3)
    assert new['heading_rad']==selected['heading_rad']
    assert new['center_xy']@new['normal_xy']==pytest.approx(old_offset)
    assert new['range_sensor_time_s']==selected['range_sensor_time_s']
    assert n.correct_edge_position(obj,new,0.,.4) is None
    # A complete ordinary-clearance route, including its turns, was admitted.
    from rgbnav.arc_planner import checked_arc_prefix
    from rgbnav.planning_clearance import PlanningChecker
    assert checked_arc_prefix(PlanningChecker(g),n.path_se2)[1] is None


def test_current_obstacle_blocks_cached_alignment(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);pose=np.array([.4,0.,1.]);g.log_odds[tuple(g.cells(pose[:2]))]=4.
    result=n.step(g,geometry(c,pose,.2),obj,.2)
    assert not result['terminal'] and result['failure']=='practical_braking_blocked'


def test_goal_candidates_stay_close_to_centerline(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);f=n.edge_alignment.front(.2)
    goals=n.goal_candidates(g,np.array([0.,0.,0.]),f)
    tangent=np.array([-f['normal_xy'][1],f['normal_xy'][0]])
    assert len(goals) and np.max(abs((goals[:,:2]-f['center_xy'])@tangent))<=.025+1e-8


def test_selected_edge_keeps_background_plane_uncertainty_standoff(monkeypatch):
    c,g,n,obj=fixture(monkeypatch);f=n.edge_alignment.front(.2);f['minimum_target_standoff_m']=.7
    assert n.depth_guard_floor==0.
    goals=n.goal_candidates(g,np.array([0.,0.,0.]),f)
    assert len(goals) and np.min((goals[:,:2]-f['center_xy'])@f['normal_xy'])>=.7-1e-8
