"""A full-volume failure cannot disappear via the legacy fine-proof fallback."""
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_evidence import PersistentEvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.contracts import State


def checker(mode='full',low=.05):
    c=load_nav3d();c['mapping']['extent_m']=2.;c['mapping']['z_min_m']=low
    g=PersistentEvidenceMap(c);g.time=0.;g.free_at[:]=0.;g.current_pose=np.array([-.8,-.8,0.]);g.revision+=1
    x=DepthV2Checker(g,dict(backend_mode=mode,require_full_padded_height=True,heading_bins=64))
    return g,x


@pytest.mark.parametrize('time_s,budget',[(None,None),(.4,.001),(20.,.01)])
def test_strict_backend_never_falls_back_to_clipped_legacy_height(time_s,budget):
    _,x=checker()
    assert x.assess([0,0,0],evaluation_time_s=time_s,evaluation_budget_m=budget)['reason']=='v2_full_padded_height_out_of_map'
    assert x.exact_fallbacks==0


def test_shadow_keeps_legacy_authority_and_reports_strict_disagreement():
    _,x=checker('shadow')
    assert x.assess([0,0,0])['valid']
    assert x.last_v2_query.state==State.OUT_OF_MAP
    assert x.shadow_disagreements==1 and x.stats()['shadow_motion_authority'] is False


def test_full_covered_map_can_use_measured_layer_fast_path():
    _,x=checker('full',0.)
    assert x.assess([0,0,0])['valid'] and x.fast_certificates==1


def test_new_occupied_map_revision_invalidates_layer_certificate():
    g,x=checker('full',0.);assert x.assess([0,0,0])['valid']
    cell=g.cells([0,0]);z=int(np.argmin(abs(g.z-.7)));g.occupied[*cell,z]=True;g.revision+=1
    assert not x.assess([0,0,0])['valid']


def test_disabled_backend_preserves_legacy_queries():
    _,x=checker('off')
    assert x.assess([0,0,0])['valid'] and x.shadow_checks==0


def test_required_height_cannot_be_disabled_in_configuration():
    g,_=checker('off')
    with pytest.raises(ValueError):DepthV2Checker(g,dict(backend_mode='full',require_full_padded_height=False))


def test_fixed_prior_does_not_authorize_the_band_below_its_registered_height(monkeypatch):
    g,x=checker('full',0.);g.free_at[:]=-np.inf;g.revision+=1
    g.current_pose=np.zeros(3);x.anchor=np.zeros(3)
    # Source measurements deliberately prove nothing. Actual self body is
    # not an exemption for its external lower safety margin.
    monkeypatch.setattr(g,'fine_certified',lambda keys,points,*a,**kw:np.zeros(len(keys),bool))
    report=x.assess([0,0,0])
    assert not report['valid']
    assert np.any(report['missing_xyz'][:,2]<.05)


def test_future_layer_certificate_covers_static_time_and_nominal_budget():
    g,x=checker('full',0.);g.seen[:]=2;g.revision+=1
    report=x.assess([0,0,0],evaluation_time_s=5.,evaluation_budget_m=.008)
    assert report['valid'] and x.fast_certificates==1 and x.exact_fallbacks==0
    assert not x.assess([0,0,0],evaluation_time_s=5.,evaluation_budget_m=.03)['valid']


def test_recent_layer_proof_cannot_be_extended_past_source_expiry():
    _,x=checker('full',0.)
    assert x.assess([0,0,0],evaluation_time_s=2.9,evaluation_budget_m=.004)['valid']
    assert not x.assess([0,0,0],evaluation_time_s=3.1,evaluation_budget_m=.004)['valid']


def test_native_continuous_sweep_and_all_brakes_use_same_complete_height():
    g,x=checker('full',0.);g.seen[:]=2;g.revision+=1
    assert x.motion([0,0,0],[.12,.3],.4)
    assert x.certify_native_lease([0,0,0],[.06,.2],[.12,.3])
    assert x.continuous_motions==1 and x.continuous_leases==1
    assert x.expanded and all(a.physical_boxes==g.config['robot']['collision_boxes_base'] for a in x.expanded.values())


def test_native_sweep_margin_does_not_become_a_larger_self_body_exemption():
    g,x=checker('full',0.);g.current_pose=np.zeros(3);x.anchor=None
    expanded=x._with_extra(.1)
    indices,_=expanded._indices([0,0,0]);coarse=indices[g.xy(indices[:,:2])[:,0]>.28]
    fine,keys,pending=expanded._fine_boxes(np.zeros(3),coarse,np.eye(2))
    outside=fine[:,0]>.29
    assert outside.any() and pending[outside].all()


def test_native_lease_cannot_borrow_missing_vertical_map_band():
    _,x=checker('full')
    assert not x.certify_native_lease([0,0,0],[0,0],[0,.6])


def test_full_runtime_configuration_extends_storage_without_expanding_prior():
    from rgbd_v2.policy import DepthV2Policy
    from rgbd_v2.evidence_map import DepthV2EvidenceMap
    from rgbd_v2.planner_adapter import RoutePlannerAdapter
    path=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_full_v1.json'
    c=load_nav3d(path);c['mapping']['extent_m']=2.
    assert c['mapping']['z_min_m']==0 and c['mapping']['obstacle_pixel_stride']==1
    assert c['development']['stage2_navigation']['start_prior_z_bounds_m']==[.05,1.15]
    policy=DepthV2Policy(c,'board')
    assert isinstance(policy.grid,DepthV2EvidenceMap) and isinstance(policy.body_planner,RoutePlannerAdapter)
    assert not policy._lease_safe([0,0,0],[0,0],[.01,0])
