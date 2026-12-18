"""Slice membership, separate measurement errors, gaps and navigation gates."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.height_slices import HeightSliceIndex
from rgbd_v2.body_model import BodyModel
from rgbd_v2.validation import geometry_preflight
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.required_volume import occupied_status,required_parts
from rgbd_v2.diagnostics import export_layers

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_height_slices_v1.json'


def index(capacity=1000000):return HeightSliceIndex([0,0,-.05],[.05]*3,(20,20,24),capacity)


@pytest.mark.parametrize('height,in_slice',[(0.,False),(.01,False),(.0199,False),(.02,True),(.0201,True),(.24,True),(.2401,False)])
def test_original_point_height_selects_the_layer_before_raster(height,in_slice):
    s=index();s.add([[.025,.025,height]],0.,1,0.)
    assert bool(s.project(.02,.24)['measured'].any())==in_slice


def test_a_floor_voxel_crossing_the_base_boundary_does_not_raise_the_floor():
    s=index();s.add([[.025,.025,0.]],.001,1,0.)
    p=s.project(.02,.24)
    assert not p['measured'].any() and not p['uncertain'].any()


def test_only_error_crossing_is_labelled_uncertainty():
    s=index();s.add([[.025,.025,0.]],[[0,0,.03]],1,0.)
    p=s.project(.02,.24)
    assert not p['measured'].any() and p['uncertain'][0,0]


def test_two_surfaces_do_not_fill_the_empty_slice_between_them():
    s=index();s.add([[.025,.025,0.],[.025,.025,.04]],.001,1,0.)
    assert not s.project(.02,.03)['measured'].any()
    assert not s.project(.02,.03)['uncertain'].any()
    vertices=np.array([[x,y,z] for x,y in [(0,0),(.05,0),(.05,.05),(0,.05)] for z in [.02,.03]])
    assert s.intersect([0,0,1],vertices) is None


def test_height_filter_preserves_a_thin_obstacle_sharing_a_floor_voxel():
    s=index();s.add([[.025,.025,0.],[.026,.026,.030]],.001,1,0.)
    assert s.project(.02,.24)['measured'][0,0]
    assert s.project(.025,.035)['point_count']==1


def test_xy_error_does_not_become_a_measured_point_in_another_column():
    s=index();s.add([[.049,.025,.1]],[[.01,0,0]],1,0.)
    p=s.project(.02,.24)
    assert p['measured'][0,0] and not p['measured'][1,0] and p['uncertain'][1,0]


def test_capacity_loss_is_explicit_and_never_claims_complete_negative_evidence():
    s=index(1);s.add([[.025,.025,.03]],0.,1,0.)
    assert not s.complete and s.stats()['dropped_points']==1
    assert not s.project(.02,.24)['complete']


def test_source_arrays_are_copied_before_the_caller_can_mutate_them():
    p=np.array([[.025,.025,.03]]);s=index();s.add(p,0.,1,0.);p[:,2]=0
    assert s.project(.02,.24)['measured'][0,0]


def fixture():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=2.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.array([-.8,-.8,0.]);g.revision+=1
    return g,DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2'])


def floor(g,top=.001):
    p=np.array([[.025,.025,0.]]);e=np.array([[.001,.001,top]])
    g.height_slices.add(p,e,1,0.)
    from rgbd_v2.occupied_refinement import raster_envelopes
    ids,lo,hi=raster_envelopes(p-e,p+e,g.resolution,np.r_[g.origin,g.p['z_min_m']],np.array(g.occupied.shape))
    g.occupied.ravel()[ids]=True;g.occupied_envelopes.add(ids,lo,hi,1);g.revision+=1


def test_no_obstacle_is_not_a_free_volume_certificate():
    g,x=fixture();floor(g);x.sync();export=export_layers(x.layers)
    assert not export['body_0_occupied'].any()
    assert not export['body_0_free'].any()
    assert not x.assess([0,0,0])['valid']


def test_original_uncertainty_still_vetoes_a_nominal_floor_separated_from_body():
    g,x=fixture();floor(g,.03);report=x.assess([0,0,0])
    assert not report['valid'] and report['refinement_counts']['uncertainty_overlap']>0
    assert report['first_blocker']['occupied_envelope']['kind']=='MEASUREMENT_UNCERTAINTY'
    x.sync();export=export_layers(x.layers)
    assert not export['body_0_measured_slice_occupied'].any()
    assert export['body_0_measurement_uncertainty'].any()


def test_nominal_twenty_mm_profile_keeps_horizontal_margin_and_separate_errors():
    c=load_nav3d(PROFILE);body=BodyModel.from_config(c)
    assert body.margin==.04 and np.allclose(body.z_bounds(body.boxes[0]),[.02,.24])
    assert geometry_preflight(c)['passed']
    old=load_nav3d(PROFILE.parent/'femto_depth_v2_system_20mm_v2.json')
    assert not geometry_preflight(old)['passed']
    assert np.isclose(BodyModel.from_config(old).z_bounds(BodyModel.from_config(old).boxes[0])[0],-.02)


def test_required_body_pieces_do_not_include_the_floor_in_the_new_contract():
    g,x=fixture();indices,_=x._indices([0,0,0])
    parts=list(required_parts(g,x.boxes,[0,0,0],indices))
    assert min(p['vertices'][:,2].min() for p in parts)>=.02-1e-12


def test_slice_capacity_falls_back_to_existing_coarse_uncertainty():
    g,x=fixture();floor(g,.03);g.height_slices.complete=False;g.height_slices.chunks=[]
    report=x.assess([0,0,0])
    assert not report['valid'] and report['refinement_counts']['uncertainty_overlap']>0


def test_geometry_reset_discards_all_old_coordinate_slice_data():
    g,x=fixture();floor(g);old=g.height_slices;g._reset_geometry()
    assert g.height_slices is not old and not g.height_slices.chunks and g.height_slices.complete


def test_vertical_contract_participates_in_body_version():
    c=load_nav3d(PROFILE);body=BodyModel.from_config(c)
    assert body.signature!=BodyModel(c['robot']['collision_boxes_base'],.04).signature


def test_cached_slice_rechecks_current_occupancy_after_original_measured_clearance():
    s=index();s.add([[.025,.025,.03]],.001,1,0.)
    occupied=np.ones(s.shape,bool);first=s.project(.02,.24,occupied)
    builds=s.projection_builds;occupied[:]=False
    second=s.project(.02,.24,occupied)
    assert first['measured'].any() and not second['measured'].any() and not second['uncertain'].any()
    assert s.projection_builds==builds and s.projection_hits>0


def test_new_source_updates_cached_slice_without_rebuilding_old_sources():
    s=index();s.add([[.025,.025,0.]],.001,1,0.)
    assert not s.project(.02,.24)['measured'].any();builds=s.projection_builds
    s.add([[.025,.025,.03]],.001,2,.1)
    assert s.project(.02,.24)['measured'].any() and s.projection_builds==builds+1


def test_actual_measured_hit_takes_priority_over_an_older_error_only_hit():
    s=index();s.add([[.025,.025,0.]],[[0,0,.03]],1,0.)
    s.add([[.025,.025,.025]],0.,2,.1)
    vertices=np.array([[x,y,z] for x,y in [(0,0),(.05,0),(.05,.05),(0,.05)] for z in [.02,.03]])
    hit=s.intersect([0,0,1],vertices)
    assert hit['kind']=='MEASURED_POINT' and hit['first_sequence']==2


def test_ground_coverage_keeps_the_reference_height_and_does_not_grant_authority():
    from rgbd_v2.slice_support import observed_support
    g,x=fixture();floor(g)
    report=observed_support(g.height_slices,x.body,[0,0,0],g.occupied)
    assert report['columns_with_measured_ground']>0 and report['missing_ground_columns']>0
    assert not report['wheel_support_certified'] and not report['per_column_height_normalization']


def test_twenty_mm_contact_is_not_lost_when_center_and_size_reconstruct_the_face():
    g,x=fixture();g.height_slices.add([[.025,.025,.02]],0.,1,0.)
    low,high=x.body.z_bounds(x.body.boxes[0])
    assert low<=.02 and g.height_slices.project(low,high)['measured'].any()
