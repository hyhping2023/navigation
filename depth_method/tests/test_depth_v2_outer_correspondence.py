"""Current thin-rim evidence must survive a denser, different back surface."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json,math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbdnav.contracts import transform,pose_matrix,base_from_optical
from rgbd_v2.outer_correspondence import corresponding_outer_patch
from test_depth_v2_precision_reference import fixture

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v14.json'

def setup():
    _,t,o,e,ref,checker,goal,a=fixture();c=load_nav3d(PROFILE)
    t.config=c;o.config=c;e.config=c
    assert ref.commit(t,np.array([.7,0.,0.]),goal,a)
    y,z=np.meshgrid(np.linspace(-.29,.29,60),np.linspace(.70,.744,9))
    rim=np.column_stack([np.full(y.size,1.3),y.ravel(),z.ravel()])
    context=ref.outer_correspondence_context(t.slam,3.2,o.budget)
    return c,t,o,e,ref,checker,goal,rim,context

def test_current_thin_rim_is_matched_even_with_much_denser_inner_plane():
    c,t,o,e,r,checker,goal,rim,context=setup()
    behind=np.repeat(rim+np.array([.07,0.,-.05]),20,axis=0)
    points=np.concatenate([rim,behind]);before=points.copy()
    found=corresponding_outer_patch(points,t.fix,np.array([.7,0.,0.]),c,context)
    assert found is not None and found['qualified_outer_correspondence']
    assert found['surface'][0]==pytest.approx(1.3) and found['visible_patch_vertical_span_m']>=.035
    assert found['visible_patch_overlap_m']>=.5 and found['measured_points']>=40
    assert found['correspondence_reference_sequence']==29 and found['correspondence_reference_time_s']==2.9
    assert not found['free_space_authority'] and np.array_equal(points,before)

@pytest.mark.parametrize('kind',['no_points','behind_only','floor','flat_top','too_narrow','sparse','different_normal'])
def test_absent_or_unqualified_current_points_cannot_refresh_a_face(kind):
    c,t,o,e,r,checker,goal,points,context=setup()
    if kind=='no_points':points=points[:0]
    elif kind=='behind_only':points[:,0]+=.07
    elif kind=='floor':points[:,2]=0.
    elif kind=='flat_top':points[:,2]=.72
    elif kind=='too_narrow':points[:,1]*=.02
    elif kind=='sparse':points=points[:39]
    elif kind=='different_normal':points[:,0]+=.2*points[:,1]
    assert corresponding_outer_patch(points,t.fix,np.array([.7,0.,0.]),c,context) is None

def test_observer_uses_real_current_points_without_renewing_the_committed_reference():
    c,t,o,e,r,checker,goal,points,context=setup();pose=np.array([.7,0.,0.])
    cloud=transform(points,np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera'])))
    o.adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,None,None))
    assert o.update(SimpleNamespace(sequence=32,time_s=3.2),pose,t.fix,'sink',True,o.budget)
    assert o.source['sequence']==32 and o.source['time_s']==3.2
    assert o.source['qualified_outer_correspondence']
    assert r.reference['outer_time_s']==2.9 and r.reference['extent_time_s']==pytest.approx(2.4)
    assessment,chosen=r.assess(t,checker);assert np.allclose(chosen,goal)
    assert o.planning_geometry(t.fix)['correspondence_reference_sequence']==29

def test_missing_current_face_does_not_promote_or_timestamp_the_back_surface():
    c,t,o,e,r,checker,goal,points,context=setup();pose=np.array([.7,0.,0.]);points[:,0]+=.07
    cloud=transform(points,np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera'])))
    o.adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,None,None))
    for sequence in [32,34,36]:
        assert not o.update(SimpleNamespace(sequence=sequence,time_s=sequence*.1),pose,t.fix,'sink',True,o.budget)
    assert o.source['sequence']==29 and o.source['time_s']==2.9 and o.pending_source is None

@pytest.mark.parametrize('kind',['expired','budget','negative_budget','inactive'])
def test_context_cannot_extend_original_qualification(kind):
    c,t,o,e,r,checker,goal,points,context=setup();now=3.2;budget=o.budget
    if kind=='expired':now=47.401
    elif kind=='budget':budget=.036
    elif kind=='negative_budget':budget=-.001
    else:r.invalidate('new_map_veto')
    assert r.outer_correspondence_context(t.slam,now,budget) is None

def test_new_current_obstacle_still_invalidates_a_matched_reference():
    c,t,o,e,r,checker,goal,points,context=setup()
    checker.assess=lambda pose:dict(valid=False,reason='occupied')
    assert r.assess(t,checker) is None and r.last['status']=='precision_reference_current_endpoint_blocked'

def test_slam_reexpresses_context_with_its_original_anchor_and_age():
    from femto_dev.stage2_slam import compose,move_points
    c,t,o,e,r,checker,goal,points,context=setup();delta=np.array([.1,-.2,.04])
    t.slam.source_pose=lambda anchor,pose:compose(delta,pose)
    actual=r.outer_correspondence_context(t.slam,4.,o.budget)
    assert np.allclose(actual['surface'],move_points(context['surface'][None,:],delta)[0])
    assert actual['outer_sequence']==29 and actual['outer_time_s']==2.9 and actual['original_age_s']==pytest.approx(1.6)

@pytest.mark.parametrize('key,value',[('maximum_plane_shift_m',.1),('maximum_normal_change_rad',.3),
    ('requires_current_points',False),('writes_free_map',True),('motion_authority',True),('categories',['fridge'])])
def test_explicit_correspondence_contract_cannot_expand_authority(key,value):
    from rgbd_v2.staged_approach import configure
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_outer_correspondence'][key]=value
    with pytest.raises(ValueError):configure(c)

def test_candidate_changes_only_the_explicit_correspondence_and_retains_original_two_case_scope():
    from test_depth_v2_sync_functional_gate import runner
    c=json.loads(PROFILE.read_text());old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v13.json').read_text())
    authorization=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),120,c,False,authorization)
    with pytest.raises(ValueError):runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),121,c,False,authorization)
    c.pop('revision');old.pop('revision');c['depth_v2']['staged_approach'].pop('qualified_outer_correspondence')
    assert c==old
