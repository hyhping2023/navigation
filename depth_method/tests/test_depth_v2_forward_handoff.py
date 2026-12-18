"""Forward handover and original-ray geometry without granting unknown motion."""
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.ray_geometry import segment_intersects_prism
from rgbd_v2.height_slices import HeightSliceIndex
from rgbd_v2.startup_handoff import ForwardViewHandoff
from rgbd_v2.start_certificate import contains


PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_forward_handoff_v3.json'


def prism(x0=0.,x1=1.,y0=0.,y1=1.,z0=0.,z1=1.):
    return np.array([[x,y,z] for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)] for z in [z0,z1]])


@pytest.mark.parametrize('a,b,expected',[
    ([-1,.5,.5],[2,.5,.5],True),([0,0,0],[0,0,0],True),
    ([-1,-1,.5],[-.1,-.1,.5],False),([.5,.5,2],[.5,.5,1],True),
    ([.5,.5,2],[.5,.5,1.1],False),([0,0,2],[2,0,0],True)])
def test_exact_segment(a,b,expected):
    assert segment_intersects_prism(a,b,prism()) is expected
    assert segment_intersects_prism(b,a,prism()) is expected


def test_ray_correlation_avoids_box_corner_but_keeps_real_intersection():
    index=HeightSliceIndex([-1,-1,-1],[.1]*3,(30,30,30),uncertainty_intersection='source_ray_segment')
    index.add([[.5,.5,.5]],[[.5,0,.5]],0,0,ray_origin=[-.5,.5,1.5])
    # The error line is x+z=1; its AABB includes this unrelated corner.
    miss=prism(.05,.1,.45,.55,.05,.1)
    assert index.intersect([10,14,10],miss) is None
    hit=prism(.05,.1,.45,.55,.9,.95)
    result=index.intersect([10,14,19],hit)
    assert result is not None and result['error_geometry']=='source_ray_segment'


def handoff():
    config=load_nav3d(PROFILE)
    return ForwardViewHandoff(config['development']['stage2_navigation']['depth_v2']['startup_handoff'])


def test_handover_requires_distinct_stopped_measured_sources():
    h=handoff()
    assert not h.observe(0,0,[0,0,0],True,.389,'task',0)
    assert not h.observe(0,.1,[0,0,0],True,.389,'task',0)
    assert not h.observe(1,.1,[0,0,0],True,.389,'task',0)
    assert h.observe(2,.2,[0,0,0],True,.389,'task',0)
    assert not h.last['motion_authority'] and not h.last['full_panorama_completed']


@pytest.mark.parametrize('stopped,coverage,pose',[(False,.5,[0,0,0]),(True,.2,[0,0,0]),(True,.5,[.03,0,0])])
def test_unqualified_observation_resets_handover(stopped,coverage,pose):
    h=handoff();h.observe(0,0,[0,0,0],True,.389,'task',0)
    h.observe(1,.1,[0,0,0],True,.389,'task',0)
    assert not h.observe(2,.2,pose,stopped,coverage,'task',0)


def test_geometry_and_task_changes_require_new_stable_sources():
    h=handoff();h.observe(0,0,[0,0,0],True,.389,'task',0)
    h.observe(1,.1,[0,0,0],True,.389,'task',0)
    assert not h.observe(2,.2,[0,0,0],True,.389,'task',1)
    assert not h.observe(3,.3,[0,0,0],True,.389,'next',1)


def test_new_profile_preserves_geometry_error_prior_and_motion_contracts():
    c=load_nav3d(PROFILE);s=c['development']['stage2_navigation']
    assert s['start_prior_z_bounds_m']==[.05,1.15]
    assert c['development']['three_stage']['cleared_start_radius_m']==.5
    assert c['mapping']['depth_error_constant_m']==.015 and c['mapping']['depth_error_quadratic_m']==.0025
    assert c['robot']['collision_boxes_base'][0]['center'][2]-c['robot']['collision_boxes_base'][0]['size'][2]/2==pytest.approx(.02)
    assert s['unknown_traversable'] is False and s['reverse_allowed'] is False


@pytest.mark.parametrize('functional',[False,True])
def test_full_verified_start_profiles_keep_the_original_measurement_model(functional):
    filename='femto_depth_v2_verified_start_original_sync_v3.json' if functional else 'femto_depth_v2_verified_start_original_v3.json'
    c=load_nav3d(PROFILE.parent/filename);v=c['development']['stage2_navigation']['depth_v2']
    assert c['mapping']['depth_error_constant_m']==.015 and c['mapping']['depth_error_quadratic_m']==.0025
    assert not v.get('simulation_measurement_contract') and v['verified_start']['radius_m']==.5
    assert v['verified_start']['z_bounds_m']==[.02,1.15] and not v['verified_start']['writes_camera_free_map']
    assert v['direct_cover_budget_s']==(3. if functional else .5)
    assert v['system']['enabled'] is (not functional) and v['compact_volume_proof_telemetry']


def test_paused_functional_query_budget_cannot_be_enabled_in_a_realtime_profile():
    from rgbd_v2.configuration import apply_runtime_contract
    c=load_nav3d(PROFILE.parent/'femto_depth_v2_verified_start_original_sync_v3.json')
    c['development']['stage2_navigation']['depth_v2']['system']['enabled']=True
    with pytest.raises(ValueError,match='paused simulation'):
        apply_runtime_contract(c)


def verified_config():
    c=load_nav3d(PROFILE)
    c['development']['stage2_navigation']['depth_v2']['verified_start_certificate']={
        'revision':'rgbd-v2-verified-start-20mm-v1','verified':True,'radius_m':.5,
        'z_bounds_m':[.02,1.15],'support_verified':True,'setup_receipt_sha256':'0'*64}
    return c


def test_setup_certificate_needs_receipt_support_and_fixed_spatial_bounds():
    c=verified_config();vertices=prism(-.1,.1,-.1,.1,.02,.05)
    assert contains(c,vertices,[0,0,0])
    assert not contains(c,vertices,[1,0,0])
    assert not contains(c,prism(-.1,.1,-.1,.1,.019,.05),[0,0,0])
    del c['development']['stage2_navigation']['depth_v2']['verified_start_certificate']
    assert not contains(c,vertices,[0,0,0])


def test_verified_start_resolves_error_only_but_real_point_still_vetoes():
    from rgbd_v2.evidence_map import DepthV2EvidenceMap
    from rgbd_v2.legacy_adapter import DepthV2Checker
    from test_depth_v2_height_slices import floor
    c=verified_config();c['mapping']['extent_m']=2.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2']);x.anchor=np.zeros(3)
    floor(g,.03)
    assert x.assess([0,0,0])['valid']
    g.height_slices.add([[.025,.025,.03]],[[.001,.001,.001]],2,0.)
    g.revision+=1
    result=x.assess([0,0,0])
    assert not result['valid'] and result['refinement_counts']['measured_point_overlap']>0


def test_local_transport_never_pairs_replaced_slot_with_an_old_source(tmp_path):
    from rgbd_v2.frame_transport import publish_frame,read_frame
    rgb=np.zeros((3,4,3),np.uint8);depth=np.ones((3,4),np.float32)
    name=publish_frame(tmp_path,0,rgb,depth)
    source={'frame_file':name,'sequence':0}
    assert np.array_equal(read_frame(tmp_path,source)[1],depth)
    publish_frame(tmp_path,3,rgb,depth*2)
    assert read_frame(tmp_path,source) is None
    assert len(list(tmp_path.glob('*.npz')))==1


def test_calibrated_proxy_profile_requires_independent_receipt_and_has_no_hardware_authority():
    profile=PROFILE.parent/'femto_depth_v2_calibrated_proxy_v3.json'
    c=load_nav3d(profile)
    assert c['mapping']['depth_error_constant_m']==.001
    assert c['mapping']['depth_error_quadratic_m']==.0001
    assert c['development']['stage2_navigation']['depth_v2']['simulation_measurement_contract']['physical_sensor_accepted'] is False
    assert load_nav3d(PROFILE)['mapping']['depth_error_constant_m']==.015


def test_sealed_conservative_envelope_rejects_before_loading_raw_points(monkeypatch):
    from rgbd_v2.evidence_map import DepthV2EvidenceMap
    from rgbd_v2.required_volume import occupied_status,required_parts
    from rgbd_v2.legacy_adapter import DepthV2Checker
    from test_depth_v2_height_slices import floor
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=2.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3);floor(g,.001)
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2'])
    ijk=np.column_stack(np.nonzero(g.occupied));part=next(required_parts(g,x.boxes,[0,0,0],ijk))
    g.complete_envelope_slice_revision=g.height_slices.revision
    def forbidden(*args):raise AssertionError('Raw lookup on proven separated envelope')
    monkeypatch.setattr(g.height_slices,'intersect',forbidden)
    assert occupied_status(g,part)[0]=='COARSE_OVERLAP_ONLY'
    # An unsealed index mutation must force fine checking again.
    g.height_slices.add([[.025,.025,.03]],.001,2,0.)
    with pytest.raises(AssertionError):occupied_status(g,part)


def test_lazy_point_index_keeps_the_same_actual_collision():
    s=HeightSliceIndex([0,0,0],[.1]*3,(10,10,10),lazy_spatial_index=True)
    s.add([[.05,.05,.03]],.001,1,0.)
    assert s.chunks[0]['tree'] is None
    assert s.intersect([0,0,0],prism(0,.1,0,.1,.02,.1))['kind']=='MEASURED_POINT'
    assert s.chunks[0]['tree'] is not None


def test_cached_verified_start_nominal_check_is_invalidated_by_new_return():
    from rgbd_v2.evidence_map import DepthV2EvidenceMap
    from rgbd_v2.start_certificate import complete_nominal_empty
    c=verified_config();g=DepthV2EvidenceMap(c)
    g.height_slices.add([[.05,0,0]],.001,0,0.)
    g.complete_envelope_slice_revision=g.height_slices.revision
    assert complete_nominal_empty(g,[0,0,0])
    g.height_slices.add([[.1,0,.03]],.001,1,.1)
    g.complete_envelope_slice_revision=g.height_slices.revision
    assert not complete_nominal_empty(g,[0,0,0])


def test_semantic_shutdown_does_not_call_the_docking_configuration():
    from rgbd_v2.full_policy import DepthV2SystemPolicy
    policy=DepthV2SystemPolicy(load_nav3d(PROFILE),'board',None)
    assert isinstance(policy.close,dict)
    policy.shutdown()


def test_missing_detail_and_space_outside_verified_start_stay_rejected():
    from rgbd_v2.evidence_map import DepthV2EvidenceMap
    from rgbd_v2.legacy_adapter import DepthV2Checker
    from test_depth_v2_height_slices import floor
    c=verified_config();c['mapping']['extent_m']=2.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2']);x.anchor=np.zeros(3)
    assert not x.assess([.4,0,0])['valid']
    floor(g,.03);g.height_slices.complete=False;g.revision+=1
    assert not x.assess([0,0,0])['valid']
