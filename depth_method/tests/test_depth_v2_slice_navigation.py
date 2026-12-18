"""Execution rejection is partial; accepting and displayed proofs stay complete."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.body_model import BodyModel
from rgbd_v2.contracts import Version
from rgbd_v2.layered_map import LayeredMap,Snapshot
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.validation import geometry_preflight
from test_depth_v2_height_slices import floor

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_slice_navigation_v2.json'


def fixture():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=2.
    c['development']['stage2_navigation']['depth_v2']['traversability']['soft_query_budget_s']=30.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.array([-.8,-.8,0.]);g.revision+=1
    return g,DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2'])


def snapshot(body,revision=1,occupied=False,uncertain=False,deadline=10.):
    shape=(40,40,24);bits=np.zeros(shape,bool);free=np.ones(shape,bool)
    projection=[]
    for i in range(2):
        measured=np.zeros(shape[:2],bool);pending=measured.copy()
        if i==0:measured[20,20]=occupied;pending[20,20]=uncertain
        projection.append(dict(measured=measured,uncertain=pending,complete=True))
    s=Snapshot.create(bits,free,(-1.,-1.,-.05),(.05,)*3,0.,deadline,
                      Version(0,revision,'fixture',body.signature))
    return replace(s,height_slices=tuple(projection))


def test_early_rejection_never_queries_free_space_or_claims_a_complete_gap_map(monkeypatch):
    g,x=fixture();floor(g,.03)
    def forbidden(*args,**kwargs):raise AssertionError('Unrelated free query on a known rejection')
    monkeypatch.setattr(g,'qualify_coarse',forbidden)
    monkeypatch.setattr(x.required,'prove_part',forbidden)
    report=x.assess_execution([0,0,0])
    assert not report['valid'] and report['v2_state']=='UNCERTAINTY_OVERLAP'
    assert report['assessment_complete'] is False and report['unchecked_parts_not_classified']
    assert 'refinement_counts' not in report and not len(report['missing_xyz'])
    assert x.sync_key is None and not x.required.reports
    assert x.diagnostic(report)['assessment_mode']=='execution_rejection_only'


def test_early_and_complete_rejection_agree_but_only_complete_query_inventories_gaps():
    g,x=fixture();floor(g,.03)
    quick=x.assess_execution([0,0,0]);full=x.assess([0,0,0])
    assert quick['valid']==full['valid']==False and quick['reason']==full['reason']
    assert full['assessment_complete'] and full['refinement_counts']['unobserved']>0
    assert x.required.stats()['early_execution_rejections']==1


def test_absence_of_obstacle_does_not_authorize_an_execution():
    _,x=fixture();report=x.assess_execution([0,0,0])
    assert not report['valid'] and report['v2_state']=='UNKNOWN'
    assert report['assessment_mode']=='complete_required_volume'


def test_early_occupied_probe_is_not_cached_across_measurement_changes():
    g,x=fixture();floor(g,.03);assert not x.assess_execution([0,0,0])['valid']
    g.occupied[:]=False;g.revision+=1
    # Occupancy gone still needs all original free proofs; no stale rejection.
    report=x.assess_execution([0,0,0])
    assert report['v2_state']=='UNKNOWN' and report['assessment_complete']


def test_accepting_execution_still_uses_the_complete_body_check():
    g,x=fixture();g.free_at[:]=0.;g.seen[:]=2;g.revision+=1
    report=x.assess_execution([0,0,0])
    assert report['valid'] and x.fast_certificates==1
    assert x.required.stats()['early_execution_rejections']==0


@pytest.mark.parametrize('pose,stamp,budget',[
    ([0,0,float('nan')],0.,0.),([0,0,0],-1.,0.),([0,0,0],0.,-.1),
    ([0,0,0],float('inf'),0.)])
def test_fast_execution_probe_rejects_invalid_pose_and_horizons(pose,stamp,budget):
    _,x=fixture()
    with pytest.raises(ValueError):x.assess_execution(pose,evaluation_time_s=stamp,evaluation_budget_m=budget)


def test_incremental_measured_slice_change_invalidates_a_free_heading_field():
    body=BodyModel.from_config(load_nav3d(PROFILE))
    layers=LayeredMap(body,incremental_slices=True,eager_heading_masks=False)
    layers.update(snapshot(body));assert layers.mask_builds==0
    assert layers.check_body([0,0,0]).valid;builds=layers.mask_builds
    layers.update(snapshot(body,2,occupied=True))
    assert not layers.check_body([0,0,0]).valid
    assert layers.mask_builds==builds and layers.mask_region_updates>0


def test_error_slice_change_without_any_coarse_change_removes_free_certificate():
    body=BodyModel.from_config(load_nav3d(PROFILE))
    layers=LayeredMap(body,incremental_slices=True,eager_heading_masks=False)
    layers.update(snapshot(body));assert layers.check_body([0,0,0]).valid
    layers.update(snapshot(body,2,uncertain=True))
    assert not layers.check_body([0,0,0]).valid and layers.layers[0][4].any()


def test_unchanged_slice_keeps_heading_fields_and_builds_no_unused_headings():
    body=BodyModel.from_config(load_nav3d(PROFILE))
    layers=LayeredMap(body,incremental_slices=True,eager_heading_masks=False)
    layers.update(snapshot(body));layers.check_body([0,0,0]);count=layers.mask_builds
    layers.update(snapshot(body,2));layers.check_body([0,0,0])
    assert layers.mask_builds==count==2 and layers.mask_region_updates==0


def test_geometry_change_discards_old_heading_fields():
    body=BodyModel.from_config(load_nav3d(PROFILE))
    layers=LayeredMap(body,incremental_slices=True,eager_heading_masks=False)
    first=snapshot(body);layers.update(first);layers.check_body([0,0,0]);count=layers.mask_builds
    layers.update(replace(first,version=replace(first.version,geometry=1)))
    assert not layers.free_masks
    assert layers.check_body([0,0,0]).valid and layers.mask_builds==count+2


def test_incremental_slice_fields_match_fresh_full_rebuilds():
    body=BodyModel.from_config(load_nav3d(PROFILE))
    incremental=LayeredMap(body,incremental_slices=True,eager_heading_masks=False)
    poses=[[a,b,yaw] for a,b in [(-.3,-.3),(0,0),(.3,.3)] for yaw in [0,.4,1.7]]
    for revision in range(1,6):
        s=snapshot(body,revision,occupied=revision in [2,3],uncertain=revision==4,
                   deadline=10.-revision*.1)
        incremental.update(s);fresh=LayeredMap(body);fresh.update(s)
        for pose in poses:
            assert incremental.check_body(pose).state==fresh.check_body(pose).state


def test_new_configuration_retains_original_geometry_errors_and_prior():
    old=load_nav3d(PROFILE.parent/'femto_depth_v2_height_slices_v1.json');new=load_nav3d(PROFILE)
    assert old['robot']==new['robot'] and old['mapping']==new['mapping']
    assert old['execution']==new['execution'] and geometry_preflight(new)['passed']
    for key in ('depth_error_constant_m','depth_error_quadratic_m'):
        assert old['mapping'][key]==new['mapping'][key]
    assert new['development']['stage2_navigation']['start_prior_z_bounds_m']==[.05,1.15]
    g,_=fixture();assert len(g.height_slices.bands)==2
