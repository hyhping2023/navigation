"""Source-bound local history, expiry and chronological obstacle vetoes."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_evidence import PersistentEvidenceMap
from femto_dev.stage2_local_evidence import return_indices
from rgbdnav.contracts import base_from_optical,transform


def fixture():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json')
    c['mapping']['extent_m']=4.
    c['development']['stage2_navigation']['evidence'].update(local_history_queries=True,replay_projection_cache=True)
    g=PersistentEvidenceMap(c);g.lazy_history_active=True;g.time=10.;g.pose_budget=.01
    point=transform(np.array([[0.,0.,1.]]),base_from_optical(g.camera))[0]
    cell=g.cells(point[:2]);z=int(np.floor((point[2]-g.p['z_min_m'])/g.z_resolution))
    indices=np.array([[*cell,z]]);flat=np.ravel_multi_index(tuple(indices.T),g.occupied.shape)[0]
    depth=np.full((512,512),2.5,np.float32);depth.setflags(write=False)
    camera_from_map=np.linalg.inv(base_from_optical(g.camera))
    return g,indices,int(flat),depth,camera_from_map


def test_local_static_proof_keeps_original_witness_times_and_budget():
    g,indices,key,depth,camera=fixture()
    g.archive=[(.0,.0,0,camera,depth),(.2,.001,1,camera,depth),(.4,.002,2,camera,depth)]
    assert g.qualify_coarse(indices).all()
    assert g.lazy_coarse_certificates[key]==(.2,.001)
    assert abs(float(g.free_at.ravel()[key])-.2)<1e-7
    g.pose_budget=.03
    assert not g.qualify_coarse(indices).any() and not g.free_voxels().ravel()[key]
    g.pose_budget=.01;g.time=122.
    assert not g.qualify_coarse(indices).any()


def test_one_new_source_cannot_borrow_an_expired_repeated_seen_counter():
    g,indices,key,depth,camera=fixture()
    g.archive=[(.0,.0,0,camera,depth),(.2,.001,1,camera,depth)]
    assert g.qualify_coarse(indices).all()
    g.time=122.;g.archive.append((122.,.01,2,camera,depth));g.revision+=1
    assert g.qualify_coarse(indices).all()  # One real, recent proof is allowed.
    assert g.seen.ravel()[key]==1
    g.time=126.;g.revision+=1
    assert not g.qualify_coarse(indices).any() and not g.free_voxels().ravel()[key]


def test_invalid_pixels_cannot_create_a_local_history_proof():
    g,indices,key,depth,camera=fixture()
    invalid=np.zeros_like(depth);invalid.setflags(write=False)
    g.archive=[(.0,.0,0,camera,invalid),(.2,.0,1,camera,invalid)]
    assert not g.qualify_coarse(indices).any()
    assert not np.isfinite(g.free_at.ravel()[key]) and key not in g.lazy_coarse_certificates


def test_historical_occupancy_requires_four_proofs_after_the_latest_hit():
    g,indices,key,depth,camera=fixture();g.occupied.ravel()[key]=True
    g.lazy_last_hit_sequence.ravel()[key]=0
    g.archive=[(i*.2,.0,i,camera,depth) for i in range(1,4)]
    g.refresh_occupancy(indices)
    assert g.occupied.ravel()[key]
    g.archive.append((.8,.0,4,camera,depth));g.revision+=1
    g.refresh_occupancy(indices)
    assert not g.occupied.ravel()[key] and g.lazy_history_cleared==1
    g.occupied.ravel()[key]=True;g.lazy_last_hit_sequence.ravel()[key]=3;g.revision+=1
    g.refresh_occupancy(indices)
    assert g.occupied.ravel()[key]  # Three old proofs precede the new hit.


def test_unobserved_frame_interrupts_a_historical_clearing_sequence():
    g,indices,key,depth,camera=fixture();g.occupied.ravel()[key]=True
    g.lazy_last_hit_sequence.ravel()[key]=0
    invalid=np.zeros_like(depth);invalid.setflags(write=False)
    g.archive=[(.2,.0,1,camera,depth),(.4,.0,2,camera,depth),(.6,.0,3,camera,invalid),
        (.8,.0,4,camera,depth),(1.,.0,5,camera,depth),(1.2,.0,6,camera,depth)]
    g.refresh_occupancy(indices);assert g.occupied.ravel()[key]
    g.archive.append((1.4,.0,7,camera,depth));g.revision+=1
    g.refresh_occupancy(indices);assert not g.occupied.ravel()[key]


def test_local_return_projection_matches_normal_measured_hit_projection():
    g,_,_,depth,_=fixture();g.lazy_history_active=False;g.time=-np.inf
    pose=np.array([.03,-.01,.15]);g._integrate_measured(SimpleNamespace(depth_m=depth,time_s=1.,sequence=1),pose)
    assert np.array_equal(np.flatnonzero(g.occupied),return_indices(g,depth,pose))


def test_corrected_history_matches_eager_local_queries_without_global_free_replay():
    from femto_dev.stage2_local_evidence import rebuild_history
    from femto_dev.stage2_evidence import DepthSource
    g,_,_,depth,_=fixture();g.lazy_history_active=False
    c=g.config
    eager=PersistentEvidenceMap(c);lazy=PersistentEvidenceMap(c)
    delta=np.array([.01,-.01,.005])
    graph=SimpleNamespace(correction_revision=1,source_pose=lambda anchor,pose:pose+delta)
    sources=[DepthSource(i*.2,i,0,np.array([0.,0.,yaw]),depth) for i,yaw in enumerate(np.linspace(-.6,.6,9))]
    for source in sources:
        eager._integrate_measured(SimpleNamespace(depth_m=source.depth,time_s=source.time_s,sequence=source.sequence),source.odom_pose+delta)
    lazy.slam=graph;lazy.sources=sources;lazy._reset_geometry();rebuild_history(lazy)
    eager.time=lazy.time=10.
    # Query only geometry supported by repeated old measurements. The lazy
    # map must obtain its proofs from the same raw sources, not an old raster.
    cells=np.column_stack(np.nonzero(eager.free_voxels()&~eager.occupied))[::71]
    assert len(cells)>10 and not np.isfinite(lazy.free_at).any()
    lazy.refresh_occupancy(cells)
    assert lazy.qualify_coarse(cells).all()
    assert lazy.time==10. and all(t<=1.6 for t,_,_,_,_ in lazy.archive)


def test_entire_new_body_is_certified_locally_without_an_old_free_raster():
    from femto_dev.stage2_body import LayeredBodyChecker
    g,_,_,depth,camera=fixture()
    g.archive=[(.0,.0,0,camera,depth),(.2,.0,1,camera,depth)]
    checker=LayeredBodyChecker(g)
    assert not np.isfinite(g.free_at).any()
    assert checker.assess(np.array([1.2,0.,0.]))['valid']
    assert not checker.assess(np.array([1.9,0.,0.]))['valid']
    assert not np.isfinite(g.free_at[0,0]).any()  # No unqueried space is filled.


def test_support_route_choice_uses_measured_access_before_detection_confidence(monkeypatch):
    from femto_dev.stage2_nav3d import Nav3DPolicy
    g,_,_,_,_=fixture();p=Nav3DPolicy(g.config,'board')
    p.semantic_search_memory.instances=[dict(id=i,inspections=0,anchor_id=0,source_pose=[0.,0.,0.],
        center=center,time_s=1.,score=score,cropped_left=False,cropped_right=False)
        for i,center,score in [(0,[2.,-2.,.8],.99),(1,[2.,0.,.8],.6)]]
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:q)
    monkeypatch.setattr(p,'_support_departure_length',lambda pose,bearing,maximum:.1 if bearing<-.1 else .6)
    choice=p._choose_support_task(SimpleNamespace(time_s=1.),np.zeros(3))
    assert choice[0]['id']==1 and choice[2]==.6
    shorter=next(x for x in p.semantic_support_queries if x['instance_id']==0)
    assert shorter['eligible'] and shorter['measured_prefix_m']==.1
    assert shorter['task_goal_is_hypothesis']


def test_support_hypothesis_with_no_known_departure_does_not_preempt_exploration():
    from femto_dev.stage2_nav3d import Nav3DPolicy
    g,_,_,_,_=fixture();p=Nav3DPolicy(g.config,'board');p.stage=2
    p.grid=g
    from femto_dev.stage2_body import LayeredBodyChecker
    p.checker=LayeredBodyChecker(g)
    p.settings['semantic_search']['joint_support_route_selection']=True
    p.semantic_search_memory.instances=[dict(id=0,inspections=0,anchor_id=0,source_pose=[0.,0.,0.],
        center=[2.,-2.,.8],time_s=10.,score=.99,cropped_left=False,cropped_right=False)]
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:q)
    before=g.free_at.copy()
    assert p._semantic_search_guidance(SimpleNamespace(time_s=10.,sequence=100),np.zeros(3),True) is None
    assert p.semantic_search_state is None and p.view_count==0
    assert np.array_equal(before,g.free_at)


def test_support_departure_forecasts_expiry_after_turn_and_translation():
    from femto_dev.stage2_nav3d import Nav3DPolicy
    from femto_dev.stage2_body import LayeredBodyChecker
    g,_,_,depth,camera=fixture();g.pose_budget=.024;g.current_pose=np.array([1.,0.,0.])
    g.archive=[(.0,.0,0,camera,depth),(.2,.0,1,camera,depth)]
    p=Nav3DPolicy(g.config,'board');p.grid=g;p.checker=LayeredBodyChecker(g)
    length=p._support_departure_length(g.current_pose,0.,.6)
    assert length is not None and length<=.100001


def test_current_development_entry_loads_the_repair_with_original_sensor_boundaries():
    c=load_nav3d();s=c['development']['stage2_navigation']
    assert s['revision']=='rgbd-stage2-nav3d-v5'
    assert s['evidence']['local_history_queries'] and s['semantic_search']['joint_support_route_selection']
    assert not any(s[name] for name in ['lidar_used','unknown_traversable','reverse_allowed','predicted_visibility_writes_map'])


def test_current_body_and_fixed_prior_do_not_trigger_depth_queries_or_hide_hits(monkeypatch):
    from femto_dev.stage2_body import LayeredBodyChecker
    g,_,_,_,_=fixture();g.current_pose=np.zeros(3)
    checker=LayeredBodyChecker(g);checker.anchor=np.zeros(3)
    monkeypatch.setattr(g,'qualify_coarse',lambda *a,**k:(_ for _ in ()).throw(AssertionError('exempt volume queried')))
    assert checker.assess(np.zeros(3))['valid']
    indices,_=checker._indices(np.zeros(3));g.occupied[tuple(indices[0])]=True;g.revision+=1
    assert not checker.assess(np.zeros(3))['valid']
    assert not np.isfinite(g.free_at).any()


def test_cached_support_denial_only_defers_search_and_invalidates_on_graph_change(monkeypatch):
    from femto_dev.stage2_nav3d import Nav3DPolicy
    g,_,_,_,_=fixture();p=Nav3DPolicy(g.config,'board');p.grid=g
    calls=[]
    monkeypatch.setattr(p.semantic_search_memory,'candidates',lambda *args:calls.append(args[0]) or [])
    assert p._choose_support_task(SimpleNamespace(time_s=1.),np.zeros(3)) is None
    assert p._choose_support_task(SimpleNamespace(time_s=1.2),np.zeros(3)) is None
    assert calls==[1.]
    g.geometry_epoch+=1
    assert p._choose_support_task(SimpleNamespace(time_s=1.3),np.zeros(3)) is None
    assert calls==[1.,1.3]


def test_scoped_local_query_matches_frozen_unscoped_body_decisions():
    import importlib.util
    from femto_dev.stage2_body import LayeredBodyChecker
    frozen=Path(__file__).resolve().parent/'fixtures/frozen_unscoped_stage2_body.py'
    spec=importlib.util.spec_from_file_location('femto_dev.previous_unscoped_body',frozen)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    for q in [np.array([1.,0.,0.]),np.array([1.1,.02,.1]),np.array([1.9,0.,0.])]:
        a,_,_,depth,camera=fixture();b,_,_,_,_=fixture()
        for g in [a,b]:
            g.current_pose=np.array([1.,0.,0.]);g.archive=[(.0,.0,0,camera,depth),(.2,.0,1,camera,depth)]
        first=LayeredBodyChecker(a).assess(q);second=old.LayeredBodyChecker(b).assess(q)
        assert first['valid']==second['valid'] and first['reason']==second['reason']
        assert np.array_equal(first['missing_xyz'],second['missing_xyz'])
