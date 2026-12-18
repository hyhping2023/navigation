"""A valid current stop must finish without another approach/replanning loop."""
from pathlib import Path
import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.edge_alignment import EdgeAlignment
from rgbnav.practical_navigator import PracticalNavigator
from test_edge_alignment import confirm,target
from test_practical_motion import free_grid,geometry


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


@pytest.mark.parametrize('images',[True,False])
def test_completed_current_pose_handoff_or_missing_image_rejection_without_more_travel(monkeypatch,images):
    c=config();g=free_grid(c);n=PracticalNavigator(c);obj=target(.02);confirm(n.edge_alignment,obj)
    # This is an unselected, incomplete approach; R9 could loop despite being
    # at a safe final position with space to rotate.
    n.edge_alignment.locked=None;n.scan_complete=True;n.practical_phase=n.station_phase='travel'
    n.edge_failed_joint_routes=2  # R16 requires failed complete routes before fallback.
    n.parking=False;n.goal=np.array([.5,0.,0.]);n.path_se2=np.array([[.45,0.,1.],[.46,0.,1.]])
    pose=np.array([.45,0.,1.]);velocity=np.zeros(2);delta=np.asarray(c['execution']['max_command_delta_per_control'])
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:setattr(n,'latest_geometry',None))
    for tick in range(110):
        stamp=.2+tick/10;obj.visual_last_seen=stamp if images else -100.
        if n.station_detection_due(stamp):n.record_station_detection(stamp,int(images),accepted=images)
        result=n.step(g,geometry(c,pose,stamp),obj,stamp)
        assert result['command_vw'][0]==0.
        for _ in range(3):
            velocity+=np.clip(np.asarray(result['command_vw'])-velocity,-delta,delta)
            pose=advance(pose,velocity,1/30)
        if result['terminal'] or result.get('failure'):break
    assert n.edge_current_pose_captures==1 and n.practical_replans==1 and n.practical_stop_count==1
    if images:
        assert result['terminal'] and not result['failure']
        assert abs(pose[2])<=c['edge_alignment']['heading_tolerance_rad']
    else:assert result['failure']=='target_not_reacquired' and not result['terminal']


def test_confirmed_unselected_edge_survives_a_short_turn_without_renewing_timestamp():
    edge=EdgeAlignment(config());obj=target();confirm(edge,obj);edge.locked=None
    assert edge.front(7.)['range_sensor_time_s']==.2
    assert edge.front(8.3) is None


