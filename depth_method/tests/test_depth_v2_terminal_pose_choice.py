"""Forward-only source endpoints must be attainable and retain live proofs."""
from copy import deepcopy
from pathlib import Path
from types import MethodType
import json,math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_docking3d import AnchoredSurfaceTracker,DockingCandidates
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
from rgbd_v2.terminal_pose_choice import choose_terminal_pose
from rgbd_v2.policy import DepthV2Policy
from rgbdnav.planning import advance,wrap
from test_depth_v2_precision_reference import fixture
from test_depth_v2_sink_precision import precision_fixture

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v12.json'

def setup():
    _,t,o,e,ref,_,_,a=fixture();c=load_nav3d(PROFILE)
    t.config=c;o.config=c;e.config=c
    t.selected_parameters=(.22,0.)
    t.candidate_pose=MethodType(AnchoredSurfaceTracker.candidate_pose,t)
    t.goal=MethodType(AnchoredSurfaceTracker.goal,t)
    t.departure_turn_settings=c['development']['stage2_navigation']['depth_v2']['staged_approach']['source_departure']['turn_reserve']
    goal=t.candidate_pose(.22,0.);a.update(goal_se2=goal.tolist(),standoff_m=.22)
    assert ref.commit(t,np.zeros(3),goal,a)
    pose=goal+np.array([.009,-.04,.46])
    grid=FullHeightMap(c);grid.time=3.;grid.revision=25;grid.evidence_revision=25;grid.free_at[:]=3.
    checker=FullHeightChecker(grid,c['development']['stage2_navigation']['depth_v2'])
    return c,t,o,e,ref,checker,goal,pose

def test_real_current_endpoint_rotation_and_exit_select_a_locked_reachable_pose_without_relaxing_tolerances():
    c,t,o,e,r,checker,goal,pose=setup();times=(r.reference['outer_time_s'],r.reference['extent_time_s'],r.reference['pose_budget'])
    a,newgoal=DockingCandidates(c).assess(t,checker,pose)
    assert a['forward_terminal_pose_choice'] and np.allclose(newgoal[:2],pose[:2])
    assert .12<=a['standoff_m']<=.27 and abs(a['tangent_offset_m'])<=.075
    assert r.invalidated and r.terminal_choice_pending and r.terminal_selections==0
    assert a['terminal_rotation_sweep_certified'] and a['departure_turn_direction'] in (-1,1)
    trigger=deepcopy(a['terminal_choice_trigger'])
    assert trigger['along_m']<-.008 and trigger['lateral_m']>.025
    assert not a['terminal_choice_motion_authority'] and not a['terminal_choice_writes_free_map']
    assert json.loads(json.dumps(a))['missing_volume']['map_revision']==25
    r.invalidated=False
    a,newgoal=DockingCandidates(c).assess(t,checker,pose)
    assert a['terminal_choice_trigger']==trigger
    assert r.commit(t,pose,newgoal,a) and r.terminal_selections==1 and not r.terminal_choice_pending
    assert (r.reference['outer_time_s'],r.reference['extent_time_s'],r.reference['pose_budget'])==times
    p,_=precision_fixture();p.settings=c['development']['stage2_navigation'];p.close['yaw_tolerance_rad']=.012
    for i in range(100):
        command=DepthV2Policy._precision(p,pose,newgoal)
        assert command is not None and command[0]==0 and abs(command[1])<=.2
        pose=advance(pose,command,.1)
        if abs(wrap(newgoal[2]-pose[2]))<=.012:break
    assert abs(wrap(newgoal[2]-pose[2]))<=.012
    assert np.allclose(r.goal(t.slam),newgoal)

@pytest.mark.parametrize('kind',['old_profile','no_next_task','other_category','unqualified','not_at_boundary','far_from_goal',
    'too_close','too_far','outside_tangent','outside_finite_surface','identity_expired','no_outer_qualification',
    'no_extent','selection_budget','occupied','unknown','final_rotation_blocked','exit_blocked'])
def test_invalid_or_unneeded_current_pose_choice_cannot_authorize_an_endpoint(kind):
    c,t,o,e,r,checker,g,pose=setup()
    if kind=='old_profile':c['development']['stage2_navigation']['depth_v2']['staged_approach'].pop('forward_terminal_pose_choice')
    elif kind=='no_next_task':t.departure_turn_settings=None
    elif kind=='other_category':t.category='fridge'
    elif kind=='unqualified':r.ever_qualified=False
    elif kind=='not_at_boundary':pose=g-np.array([.05,.01,0.])
    elif kind=='far_from_goal':pose=g+np.array([.15,0.,0.])
    elif kind=='too_close':pose[0]+=.11
    elif kind=='too_far':pose[0]-=.11;r.terminal_choice_pending=True
    elif kind=='outside_tangent':pose[1]=g[1]-.08
    elif kind=='outside_finite_surface':t.fix['finite_edge_tangent_interval_m']=[.2,.3]
    elif kind=='identity_expired':t.confirmed=lambda now:False
    elif kind=='no_outer_qualification':o.source['consistent_observations']=2
    elif kind=='no_extent':o.extent.source=None
    elif kind=='selection_budget':r.terminal_selections=2
    elif kind=='occupied':checker.grid.occupied[:]=True
    elif kind=='unknown':checker.grid.free_at[:]=-np.inf
    elif kind=='final_rotation_blocked':checker.motion=lambda *args:False
    elif kind=='exit_blocked':checker.motion=lambda pose,cmd,duration:duration<3.
    assert choose_terminal_pose(t,checker,pose,r,g) is None
    assert r.terminal_selections==0 if kind!='selection_budget' else r.terminal_selections==2

@pytest.mark.parametrize('key,value',[('maximum_goal_distance_m',.5),('maximum_selections',20),
    ('motion_authority',True),('writes_free_map',True),('source_only',False)])
def test_new_terminal_choice_is_an_explicit_bounded_source_only_condition(key,value):
    from rgbd_v2.staged_approach import configure
    c=load_nav3d(PROFILE)
    c['development']['stage2_navigation']['depth_v2']['staged_approach']['forward_terminal_pose_choice'][key]=value
    with pytest.raises(ValueError):configure(c)


def test_explicit_candidate_keeps_original_two_cases_and_all_other_algorithm_parameters():
    from test_depth_v2_sync_functional_gate import runner
    current=json.loads(PROFILE.read_text());old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v11.json').read_text())
    authorization=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=current['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    values=dict(scope=runner.SYNC_SINK_SCOPE,names=list(runner.SYNC_SINK_CASES),duration=120.,settings=current,register_experiment=False,authorization=authorization)
    runner.validate_functional_scope(**values)
    for key,value in [('names',['door_cold_start_09']),('duration',121.),('register_experiment',True)]:
        changed=dict(values);changed[key]=value
        with pytest.raises(ValueError):runner.validate_functional_scope(**changed)
    current.pop('revision');old.pop('revision');current['depth_v2']['staged_approach'].pop('forward_terminal_pose_choice')
    assert current==old
