"""A convenient stop cannot preempt the first complete parking-route query."""
import json
from pathlib import Path
import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.practical_navigator import PracticalNavigator
from test_edge_alignment import confirm,target
from test_practical_motion import free_grid,geometry


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def fixture(monkeypatch):
    c=config();g=free_grid(c);n=PracticalNavigator(c);obj=target(.02);confirm(n.edge_alignment,obj)
    n.edge_alignment.locked=None;n.scan_complete=True;n.practical_phase=n.station_phase='travel'
    n.parking=False;n.goal=np.array([.5,0.,0.]);n.path_se2=np.array([[.45,0.,1.],[.46,0.,1.]])
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:setattr(n,'latest_geometry',None))
    return c,g,n,obj,np.array([.45,0.,1.])


def test_normal_complete_route_has_priority_over_convenient_current_pose(monkeypatch):
    c,g,n,obj,pose=fixture(monkeypatch)
    first=n.step(g,geometry(c,pose,.2),obj,.2)
    assert n.edge_current_pose_captures==0 and not first['terminal']
    n.step(g,geometry(c,pose,.3),obj,.3)
    assert n.plan_info['planner']=='joint_actual_entrance_and_docking'
    assert n.plan_complete and n.parking and n.edge_current_pose_captures==0
    assert n.edge_failed_joint_routes==0


def test_fallback_becomes_available_only_after_failed_complete_parking_queries(monkeypatch):
    c,g,n,obj,pose=fixture(monkeypatch);n.edge_failed_joint_routes=2
    result=n.step(g,geometry(c,pose,.2),obj,.2)
    assert result['reason']=='checked_current_edge_parking_capture' and not result['terminal']
    assert result['command_vw']==[0.,0.] and n.edge_current_pose_captures==1
    assert n.plan_info['failed_joint_routes_before_capture']==2
    assert n.practical_phase=='settle'


@pytest.mark.parametrize('minimum',[-1,True,4])
def test_bad_fallback_route_requirement_cannot_silently_change_priority(tmp_path,minimum):
    c=config();c['edge_alignment']['current_pose_after_failed_routes']=minimum
    p=tmp_path/'bad.json';p.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='failed joint routes'):load_config(p)
