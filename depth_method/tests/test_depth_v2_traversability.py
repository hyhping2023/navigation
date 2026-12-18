"""Refining coarse labels must preserve real occupied envelopes and unknowns."""
from pathlib import Path
import numpy as np
import pytest
from rgbdnav.contracts import RGBDFrame
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_body import LayeredBodyChecker
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.occupied_refinement import OccupiedEnvelopeStore,raster_envelopes,grouped_return_bounds
from rgbd_v2.required_volume import required_parts,subdivide_prism,envelope_intersects_prism
from rgbd_v2.proof_cache import VolumeProofCache
from rgbd_v2.diagnostics import export_traversability


PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_traversability_v1.json'


def fixture():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=2.
    g=DepthV2EvidenceMap(c);g.time=0.;g.free_at[:]=0.;g.seen[:]=2
    g.current_pose=np.array([-.8,-.8,0.]);g.revision+=1
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2'])
    cell=np.array([*g.cells([.025,.025]),0]);flat=int(np.ravel_multi_index(tuple(cell),g.occupied.shape))
    return g,x,cell,flat


def source(g,sequence,time_s=0.,invalid=False):
    # Synthetic visibility fixture, explicitly separate from native camera poses.
    # It provides measured pixel rectangles for the queried volumes. Geometry
    # tests below separately exercise actual native projection/integration.
    camera_from_map=np.eye(4);camera_from_map[2,3]=1.
    depth=np.full((512,512),2.,np.float32)
    if invalid:depth[:]=np.nan
    depth.setflags(write=False)
    g.archive.append((time_s,0.,sequence,camera_from_map,depth))
    return depth


def floor_envelope(g,cell,flat,top=.01,sequence=0):
    low=np.r_[g.origin+cell[:2]*g.resolution,0.]
    high=low+[g.resolution,g.resolution,top]
    g.occupied[tuple(cell)]=True
    g.occupied_envelopes.add([flat],low[None,:],high[None,:],sequence)
    g.revision+=1


def test_low_coarse_floor_hit_can_be_proved_without_erasing_occupied_cell():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat);source(g,1)
    assert not LayeredBodyChecker(g).assess([0,0,0])['valid']
    report=x.assess([0,0,0])
    assert report['valid'] and report['coarse_overlap_only_count']>0
    assert g.occupied[tuple(cell)] and g.occupied_envelopes.get(flat)['high'][2]==.01
    assert report['refinement_counts']['measured_free']>0


@pytest.mark.parametrize('top',[.02,.020001,.03,.05])
def test_uncertainty_touch_or_overlap_of_required_volume_is_rejected(top):
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat,top);source(g,1)
    report=x.assess([0,0,0])
    assert not report['valid'] and report['v2_state']=='UNCERTAINTY_OVERLAP'
    assert report['first_blocker']['occupied_envelope']['high'][2]==top


def test_clearance_above_floor_without_depth_is_still_unknown():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat)
    report=x.assess([0,0,0])
    assert not report['valid'] and report['v2_state']=='UNKNOWN'
    assert report['refinement_counts']['unobserved']>0


def test_invalid_pixels_cannot_resolve_coarse_overlap():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat);source(g,1,invalid=True)
    assert not x.assess([0,0,0])['valid']


def test_prior_cannot_authorize_the_required_two_to_five_centimeter_band():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat);x.anchor=np.zeros(3)
    assert not x.assess([0,0,0])['valid']
    assert not np.isfinite(g.free_at[tuple(cell)]) or g.occupied[tuple(cell)]


def test_missing_envelope_details_keep_coarse_occupied_veto():
    g,x,cell,flat=fixture();g.occupied[tuple(cell)]=True;g.revision+=1;source(g,1)
    report=x.assess([0,0,0])
    assert not report['valid'] and report['refinement_counts']['occupied_details_unavailable']>0


def test_new_low_return_does_not_shrink_an_old_higher_obstacle():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat,.04,0);floor_envelope(g,cell,flat,.005,1)
    source(g,2);g.time=1000.
    report=x.assess([0,0,0])
    assert not report['valid'] and g.occupied_envelopes.get(flat)['high'][2]==.04


def test_envelope_is_discarded_only_after_parent_occupancy_is_cleared():
    g,_,cell,flat=fixture();floor_envelope(g,cell,flat,.04)
    g.occupied_envelopes.discard_cleared(g.occupied);assert g.occupied_envelopes.get(flat)
    g.occupied[tuple(cell)]=False;g.occupied_envelopes.discard_cleared(g.occupied)
    assert g.occupied_envelopes.get(flat) is None


def test_every_valid_return_uncertainty_aabb_is_covered_after_grouping():
    rng=np.random.default_rng(11);points=rng.uniform([0,0,.001],[.4,.4,.8],(80,3))
    error=rng.uniform(0,.025,(80,3));origin=np.zeros(3);shape=np.array([10,10,20])
    low,high=grouped_return_bounds(points,error,.01,origin)
    ids,lo,hi=raster_envelopes(low,high,.05,origin,shape)
    stored={int(k):(a,b) for k,a,b in zip(ids,lo,hi)}
    # Independent point sampling includes all 8 original envelope corners.
    for p,e in zip(points,error):
        for signs in np.array(np.meshgrid(*[[-1,0,1]]*3)).reshape(3,-1).T:
            v=p+e*signs;key=np.floor(v/.05).astype(int)
            if ((key>=0)&(key<shape)).all():
                a,b=stored[int(np.ravel_multi_index(tuple(key),shape))]
                assert (a<=v+1e-12).all() and (b>=v-1e-12).all()


def test_recent_source_expiry_requires_two_distinct_qualified_sources():
    g,_,_,_=fixture();source(g,1);g.time=5.
    vertices=np.array([[x,y,z] for x,y in [(-.02,-.02),(.02,-.02),(.02,.02),(-.02,.02)] for z in [.2,.25]])
    cache=VolumeProofCache()
    assert not cache.certify(g,vertices,5.,0.)['valid']
    source(g,2)
    assert cache.certify(g,vertices,5.,0.)['valid']
    assert not cache.certify(g,vertices,121.,0.)['valid']
    assert not cache.certify(g,vertices,5.,.026)['valid']


def test_same_source_cannot_count_twice_for_static_volume():
    g,_,_,_=fixture();source(g,1);g.archive.append(g.archive[0]);g.time=5.
    part=next(required_parts(g,g.config['robot']['collision_boxes_base'],np.zeros(3),np.array([[20,20,0]])))
    assert not VolumeProofCache().certify(g,part['vertices'],5.,0.)['valid']


def test_query_local_coarse_proof_updates_index_in_the_same_frame():
    g,x,_,_=fixture();g.free_at[:]=-np.inf;g.seen[:]=0;g.lazy_history_active=True
    source(g,1);index=np.array([[20,20,8]])
    x.sync();version=x.layers.snapshot.version
    assert g.qualify_coarse(index).all() and g.evidence_revision>version.evidence
    x.sync();assert x.layers.snapshot.version.evidence==g.evidence_revision
    assert x.layers.snapshot.free[tuple(index[0])]
    old=g.evidence_revision;assert g.qualify_coarse(index).all();assert g.evidence_revision==old


def test_unqueried_space_is_not_labeled_as_pending_computation():
    g,x,_,_=fixture();g.free_at[:]=-np.inf;g.lazy_history_active=True;g.revision+=1
    x.sync();assert not x.layers.snapshot.pending.any()


def test_geometric_subdivision_covers_exact_original_prism_volume():
    g,x,cell,_=fixture();pose=np.array([.013,.021,.37])
    for part in required_parts(g,x.boxes,pose,[cell]):
        v=part['vertices'];poly=v[::2,:2]
        area=lambda p:abs(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))/2
        expected=area(poly)*(v[:,2].max()-v[:,2].min())
        children=list(subdivide_prism(v,.01))
        actual=sum(area(s[::2,:2])*(s[:,2].max()-s[:,2].min()) for s in children)
        assert abs(expected-actual)<1e-12


def test_new_occupied_input_invalidates_a_previously_valid_body_result():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat);source(g,1)
    assert x.assess([0,0,0])['valid'];assert x.assess([0,0,0])['valid']
    floor_envelope(g,cell,flat,.04,2)
    assert not x.assess([0,0,0])['valid']


def test_budget_exhaustion_never_authorizes_an_unprocessed_piece():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat);source(g,1)
    x.traversability['soft_query_budget_s']=1e-12
    report=x.assess([0,0,0]);assert not report['valid'] and report['v2_state']=='BUDGET_EXHAUSTED'
    assert not x.required.reports


def test_local_display_distinguishes_ground_and_robot_certification():
    g,x,cell,flat=fixture();floor_envelope(g,cell,flat);x.assess([0,0,0])
    arrays=export_traversability(x)
    assert not arrays['v2_ground_is_body_clearance'] and not arrays['v2_current_query_is_motion_certificate']
    assert arrays['v2_unqueried_robot_poses_state']=='UNCOMPUTED'


def test_native_integration_preserves_off_stride_return_and_rebuilds_envelopes():
    class Graph:
        correction_revision=0;anchor_id=0
        def source_pose(self,anchor,pose):return np.asarray(pose)+[.3,0,0]
    graph=Graph();c=load_nav3d(PROFILE);c['mapping']['extent_m']=4.
    g=DepthV2EvidenceMap(c,graph);z=np.full((512,512),np.nan,np.float32);z[257,257]=1.
    frame=lambda seq:RGBDFrame(np.zeros((512,512,3),np.uint8),z,seq*.1,seq*.1,seq*.1,seq)
    g.integrate(frame(0),np.zeros(3));old=g.occupied.copy();assert len(g.occupied_envelopes.ids)
    assert (g.occupied_envelopes.first==0).all()
    graph.correction_revision=1;g.integrate(frame(1),np.array([.3,0,0]))
    assert g.geometry_epoch==1 and not g.occupied[old].any()
    assert g.archive[0][0]==0 and (g.occupied_envelopes.first==0).all()


def test_four_independent_whole_volume_proofs_are_required_before_envelope_removal():
    g,_,cell,flat=fixture();floor_envelope(g,cell,flat,.04)
    g.lazy_history_active=True;g.lazy_last_hit_sequence[tuple(cell)]=0
    g.free_at[:]=-np.inf;g.seen[:]=0
    for i in range(1,4):source(g,i,i*.2)
    g.time=.6;g.refresh_occupancy(np.array([cell]))
    assert g.occupied[tuple(cell)] and g.occupied_envelopes.get(flat)
    source(g,4,.8);g.time=.8;g.refresh_occupancy(np.array([cell]))
    assert not g.occupied[tuple(cell)] and g.occupied_envelopes.get(flat) is None


def test_too_close_clearing_frames_do_not_remove_a_real_obstacle():
    g,_,cell,flat=fixture();floor_envelope(g,cell,flat,.04)
    g.lazy_history_active=True;g.lazy_last_hit_sequence[tuple(cell)]=0;g.free_at[:]=-np.inf
    for i in range(1,5):source(g,i,i*.01)
    g.time=.04;g.refresh_occupancy(np.array([cell]))
    assert g.occupied[tuple(cell)] and g.occupied_envelopes.get(flat)


def test_mutable_depth_and_changed_sensor_contract_never_reuse_old_positive_proofs():
    g,_,_,_=fixture();depth=source(g,1)
    part=next(required_parts(g,g.config['robot']['collision_boxes_base'],np.zeros(3),np.array([[20,20,0]])))
    cache=VolumeProofCache();assert cache.certify(g,part['vertices'],0.,0.)['valid']
    g.p['depth_error_constant_m']=2.
    assert not cache.certify(g,part['vertices'],0.,0.)['valid']
    g.p['depth_error_constant_m']=.015
    g.archive.clear();writable=np.array(depth);g.archive.append((0.,0.,2,np.eye(4),writable))
    # A mutable source may be evaluated but never stored for later reuse.
    cache.certify(g,part['vertices'],0.,0.);before=len(cache.values)
    writable[:]=np.nan;assert not cache.certify(g,part['vertices'],0.,0.)['valid']
    assert len(cache.values)==before


def test_cache_byte_budget_eviction_does_not_remove_archive_measurements():
    g,_,_,_=fixture();source(g,1)
    part=next(required_parts(g,g.config['robot']['collision_boxes_base'],np.zeros(3),np.array([[20,20,0]])))
    cache=VolumeProofCache(maximum_bytes=1024)
    assert cache.certify(g,part['vertices'],0.,0.)['valid']
    assert not cache.values and len(g.archive)==1


@pytest.mark.parametrize('stamp,budget',[(float('nan'),0.),(-1.,0.),(0.,-.1),(0.,float('inf'))])
def test_invalid_horizons_cannot_use_a_fast_free_certificate(stamp,budget):
    _,x,_,_=fixture()
    with pytest.raises(ValueError):x.assess([0,0,0],evaluation_time_s=stamp,evaluation_budget_m=budget)


def test_expanded_sweep_context_shares_only_exact_source_volume_cache():
    _,x,_,_=fixture();extra=x._with_extra(.02)
    assert extra.required.proofs is x.required.proofs
    assert extra.required.reports is not x.required.reports and extra.body.signature!=x.body.signature


def test_random_measured_points_inside_rotated_padded_body_are_never_accepted():
    g,x,_,_=fixture();rng=np.random.default_rng(20261101)
    for _ in range(30):
        pose=rng.uniform([-.2,-.2,-np.pi],[.2,.2,np.pi])
        box=x.boxes[int(rng.integers(len(x.boxes)))];center=np.asarray(box['center'])
        half=np.asarray(box['size'])/2+.04;local=center+rng.uniform(-.999,.999,3)*half
        c,s=np.cos(pose[2]),np.sin(pose[2]);world=local.copy();world[:2]=local[:2]@np.array([[c,s],[-s,c]])+pose[:2]
        keys,low,high=raster_envelopes(world[None,:]-.0001,world[None,:]+.0001,.05,
                                     np.array([*g.origin,0.]),np.asarray(g.occupied.shape))
        g.occupied[:]=False;g.occupied.ravel()[keys]=True;g.occupied_envelopes=OccupiedEnvelopeStore()
        g.occupied_envelopes.add(keys,low,high,0);g.revision+=1
        assert not x.assess(pose)['valid']


@pytest.mark.parametrize('height',[.01,.02])
def test_thin_low_obstacle_entering_required_volume_is_not_removed_as_ground(height):
    g,x,cell,flat=fixture();low=np.array([.024,.024,.021]);high=low+[.001,.001,height]
    g.occupied[tuple(cell)]=True;g.occupied_envelopes.add([flat],low[None,:],high[None,:],0);g.revision+=1
    source(g,1);assert not x.assess([0,0,0])['valid']
