"""Category-specific close control must follow the actual continuous task."""
from pathlib import Path
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.policy import DepthV2Policy

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v6.json'

def test_sink_to_fridge_restores_base_tolerances_and_return_to_sink_reapplies_them():
    c=load_nav3d(PROFILE);base=dict(c['development']['close_approach']);p=DepthV2Policy(c,'sink')
    assert p.close['lateral_tolerance_m']==.025 and p.close['yaw_tolerance_rad']==.012
    epoch=p.epoch;fixed=p.checker.anchor
    p.terminal=True;p.status='arrived_rgbd_confirmed';p.set_goal('fridge')
    assert p.close==base and p.category=='fridge' and p.stage==2 and p.epoch!=epoch
    assert p.checker.anchor is fixed and c['development']['close_approach']==base
    assert p.target.current_support.extent.source is None
    p.terminal=True;p.status='arrived_rgbd_confirmed';p.set_goal('sink')
    assert p.close['lateral_tolerance_m']==.025 and p.close['yaw_tolerance_rad']==.012


def test_initial_fridge_does_not_get_sink_precision_and_unfinished_task_cannot_switch():
    c=load_nav3d(PROFILE);p=DepthV2Policy(c,'fridge')
    assert p.close==c['development']['close_approach']
    with pytest.raises(ValueError):p.set_goal('sink')
    assert p.category=='fridge' and p.close==c['development']['close_approach']


def test_followup_category_reserves_source_standoff_and_final_task_restores_parameters():
    c=load_nav3d(PROFILE);base=dict(c['development']['close_approach']);p=DepthV2Policy(c,'sink')
    p.set_followup_goal('fridge')
    assert p.target.minimum_standoff_m==.17 and p.close['longitudinal_tolerance_m']==.008
    assert p.close['lateral_tolerance_m']==.025
    with pytest.raises(ValueError):p.set_goal('fridge')
    assert p.followup_goal_category=='fridge'  # Failed switch cannot erase task intent.
    p.terminal=True;p.status='arrived_rgbd_confirmed';p.set_goal('fridge')
    assert p.followup_goal_category is None and p.target.minimum_standoff_m is None
    assert p.close==base and p.stage==2
    with pytest.raises(ValueError):p.set_followup_goal('unknown')
    assert p.followup_goal_category is None


def test_source_candidate_selection_cannot_fall_back_to_a_trapping_closer_standoff():
    from types import SimpleNamespace
    import numpy as np
    from femto_dev.stage2_docking3d import DockingCandidates
    from test_depth_v2_staged_approach import measured_fix
    c=load_nav3d(PROFILE);candidate=DockingCandidates(c)
    tracker=SimpleNamespace(fix=measured_fix(),minimum_standoff_m=.17,selected_parameters=None,
        current_support=SimpleNamespace(planning_geometry=lambda f:None),
        candidate_pose=lambda distance,offset:np.array([distance,offset,0.]))
    checker=SimpleNamespace(assess=lambda *a,**k:dict(valid=False,occupied_xyz=np.ones((1,3)),reason='occupied'),
        grid=SimpleNamespace(revision=1),diagnostic=lambda r:dict(reason='occupied'))
    chosen,goal=candidate.assess(tracker,checker,np.zeros(3))
    assert len(candidate.last)==5 and all(x['standoff_m']==.17 for x in candidate.last)
    assert chosen['status']=='rejected_obstacle' and goal[0]==.17


def test_source_departure_configuration_cannot_invent_geometry_or_relax_motion():
    from rgbd_v2.staged_approach import configure
    for key,value in [('front_standoff_m',.25),('motion_authority',True),('uses_task_categories_only',False)]:
        c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['source_departure'][key]=value
        with pytest.raises(ValueError):configure(c)
