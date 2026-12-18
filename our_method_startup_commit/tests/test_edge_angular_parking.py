"""Facing constraints must not be replaced by an unnecessary millimeter goal."""
from pathlib import Path
import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.edge_parking import current_edge_parking
from rgbnav.practical_navigator import PracticalNavigator
from test_edge_alignment import front,target,confirm
from test_practical_motion import free_grid,geometry


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def test_valid_visual_cone_can_capture_a_safe_pose_outside_redundant_35mm_gate():
    c=config();g=free_grid(c);n=PracticalNavigator(c);n.precision_quality_good=True
    n.actuator_time=0.;n.actuator_velocity=np.zeros(2);obj=target();obj.visual_last_seen=-100.
    p=np.array([.45,.08,0.]);f=front(0.,edge_alignment_confirmed=True)
    cert=current_edge_parking(n,g,p,obj,0.,f,standoff_slack_m=.08)
    assert cert is not None and cert['lateral_m']==pytest.approx(-.08)
    assert cert['ordinary_margin_m']>=.07
    del c['edge_alignment']['current_pose_lateral_tolerance_m']
    assert current_edge_parking(n,g,p,obj,0.,f,standoff_slack_m=.08) is None


def test_larger_lateral_limit_cannot_bypass_the_unchanged_visual_cone():
    c=config();g=free_grid(c);n=PracticalNavigator(c);n.precision_quality_good=True
    n.actuator_time=0.;n.actuator_velocity=np.zeros(2);obj=target();obj.visual_last_seen=-100.
    assert current_edge_parking(n,g,np.array([.45,.115,0.]),obj,0.,
        front(0.,edge_alignment_confirmed=True),standoff_slack_m=.08) is None


def test_small_visual_trim_finishes_by_rotation_without_starting_a_position_correction(monkeypatch):
    c=config();g=free_grid(c);n=PracticalNavigator(c);obj=target(.08);confirm(n.edge_alignment,obj)
    n.scan_complete=True;n.practical_phase=n.station_phase='travel';n.parking=n.plan_complete=True
    n.goal=np.array([.45,0.,0.]);pose=np.array([.45,0.,0.]);velocity=np.zeros(2)
    delta=np.asarray(c['execution']['max_command_delta_per_control']);fine=False
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:setattr(n,'latest_geometry',None))
    for tick in range(100):
        t=.2+tick/10;obj.visual_last_seen=t
        if n.station_detection_due(t):n.record_station_detection(t,1)
        result=n.step(g,geometry(c,pose,t),obj,t)
        fine|=result['reason']=='practical_fine_visual_heading_trim'
        assert result['command_vw'][0]==0.
        for _ in range(3):
            velocity+=np.clip(np.asarray(result['command_vw'])-velocity,-delta,delta)
            pose=advance(pose,velocity,1/30)
        if result['terminal'] or result.get('failure'):break
    assert fine and result['terminal'] and not result.get('failure')
    assert n.edge_position_corrections==n.edge_correction_attempts==0
    assert abs(obj.bearing_error(pose,t))<=c['edge_alignment']['visual_bearing_tolerance_rad']
    assert abs(pose[2])<=c['edge_alignment']['heading_tolerance_rad']
