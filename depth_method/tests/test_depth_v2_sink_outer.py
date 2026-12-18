"""Sink identity refers to the basin; clearance refers to its measured frame."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_support_geometry import CurrentSupportGeometry
from rgbdnav.contracts import base_from_optical,pose_matrix,transform
from rgbd_v2.staged_approach import configure
from test_depth_v2_staged_approach import facade

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v3.json'


def fixture(new=True,complete=True):
    c=load_nav3d(PROFILE if new else PROFILE.with_name('femto_depth_v2_staged_recovery_v2.json'))
    fix=dict(center=np.array([1.85,0.,.67]),surface=np.array([1.8,0.,.65]),normal=np.array([-1.,0.]),
        finite_edge_tangent_interval_m=[-.3,.3],surface_source_height_range_m=[.57,.72],
        finite_surface_validated=True,time_s=1.,sequence=10,geometry_source_time_s=1.)
    pose=np.array([1.1,0.,0.]);points=np.concatenate((facade(1.8,.57,.72),facade(1.69,.80,.85)))
    cloud=transform(points,np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera'])))
    adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,None,None))
    observer=CurrentSupportGeometry(c,adapter,SimpleNamespace(anchor_id=0,source_pose=lambda a,q:q))
    return c,fix,pose,observer


def test_sink_frame_updates_approach_plane_without_reclassifying_or_extending_semantics():
    c,fix,pose,o=fixture();old=deepcopy(fix)
    for seq,t in [(10,1.),(12,1.2),(14,1.4)]:
        assert o.update(SimpleNamespace(sequence=seq,time_s=t),pose,fix,'sink',True,.01)
    g=o.planning_geometry(fix)
    assert g['surface'][0]==pytest.approx(1.69) and g['outward_shift_m']==pytest.approx(.11)
    assert g['consistent_observations']==3 and g['geometry_kind']=='observed_outer_support'
    assert np.array_equal(fix['center'],old['center']) and np.array_equal(fix['surface'],old['surface'])
    assert fix['time_s']==old['time_s'] and not g['free_space_authority'] and not g['semantic_confirmation_refreshed']


def test_previous_candidate_and_unconfirmed_target_do_not_gain_outer_surface_authority():
    _,fix,pose,o=fixture(False)
    assert not o.update(SimpleNamespace(sequence=10,time_s=1.),pose,fix,'sink',True,.01)
    _,fix,pose,o=fixture(True)
    assert not o.update(SimpleNamespace(sequence=10,time_s=1.),pose,fix,'sink',False,.01)


def test_losing_the_frame_cannot_replace_it_by_the_inset_basin_or_extend_its_age():
    c,fix,pose,o=fixture()
    for seq,t in [(10,1.),(12,1.2),(14,1.4)]:o.update(SimpleNamespace(sequence=seq,time_s=t),pose,fix,'sink',True,.01)
    cloud=transform(facade(1.8,.57,.72),np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera'])))
    o.adapter.project=lambda f:(None,cloud,None,None,None,None,None)
    assert not o.update(SimpleNamespace(sequence=30,time_s=3.),pose,fix,'sink',True,.01)
    assert o.planning_geometry(fix)['surface'][0]==pytest.approx(1.69)
    assert o.source['sequence']==14 and o.source['time_s']==1.4
    o.now=16.41;fix['time_s']=16.4
    assert o.planning_geometry(fix) is None


def test_sink_retention_still_needs_three_sources_and_original_pose_bound():
    _,fix,pose,o=fixture()
    for seq,t in [(10,1.),(12,1.2)]:o.update(SimpleNamespace(sequence=seq,time_s=t),pose,fix,'sink',True,.01)
    o.now=2.;assert o.planning_geometry(fix) is None
    _,fix,pose,o=fixture()
    for seq,t in [(10,1.),(12,1.2),(14,1.4)]:
        assert o.update(SimpleNamespace(sequence=seq,time_s=t),pose,fix,'sink',True,.01)
    o.now=3.;assert o.planning_geometry(fix) is not None
    o.budget=.036;assert o.planning_geometry(fix) is None


@pytest.mark.parametrize('categories',[['sink'],['fridge','board'],['fridge','sink','board']])
def test_extension_is_bounded_to_fridge_and_sink(categories):
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['outer_surface']['categories']=categories
    with pytest.raises(ValueError):configure(c)


def test_sink_geometry_revision_remains_in_exact_two_case_sync_scope():
    from test_depth_v2_sync_functional_gate import runner
    c=runner.read(PROFILE);a=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),120,c,False,a)
    with pytest.raises(ValueError):runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,['door_cold_start_09'],120,c,False,a)
