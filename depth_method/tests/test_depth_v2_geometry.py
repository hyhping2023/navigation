"""Independent counterexamples for height projection, cell coverage and motion."""
import math
from dataclasses import replace
import numpy as np
import pytest
from rgbd_v2.body_model import BodyModel
from rgbd_v2.contracts import State,Version
from rgbd_v2.layered_map import LayeredMap,Snapshot
from rgbd_v2.footprint_cache import FootprintCache
from rgbd_v2.swept_checker import SweptChecker
from rgbd_v2.planner import Planner


def world(z_min=0.,free=True):
    body=BodyModel([dict(name='base',center=[-.0105,0,.15],size=[.576,.456,.18]),
                    dict(name='upper',center=[-.03,0,.65],size=[.25,.475,.77])])
    shape=(80,80,24 if z_min==0 else 22)
    occupied=np.zeros(shape,bool);freedom=np.full(shape,free,bool)
    version=Version(0,0,'camera',body.signature,'test')
    snapshot=Snapshot.create(occupied,freedom,(-2.,-2.,z_min),(.05,)*3,0.,100.,version)
    layers=LayeredMap(body);layers.update(snapshot)
    return body,layers


def obstacle(layers,point):
    s=layers.snapshot;occupied=s.occupied.copy()
    cell=np.floor((np.asarray(point)-s.origin)/s.resolution).astype(int)
    occupied[tuple(cell)]=True
    layers.update(Snapshot.create(occupied,s.free,s.origin,s.resolution,s.time_s,s.valid_until_s,
                                  replace(s.version,revision=s.version.revision+1)))


def execution():
    return dict(control_hz=30,command_lease_s=.2,max_command_delta_per_control=[.02,.05])


def test_registered_height_gap_is_explicit_and_cannot_be_projected_away():
    body,layers=world(.05)
    report=body.audit_height(.05,1.15)
    assert not report['full_padded_volume_covered']
    assert report['failures'][0]['missing_below_m']==pytest.approx(.03)
    assert layers.check_body([0,0,0]).state==State.OUT_OF_MAP


def test_full_domain_two_layers_accept_open_space():
    _,layers=world()
    assert layers.check_body([0,0,0]).valid
    assert layers.check_body([0,0,math.pi/3]).valid


def test_upper_overhang_does_not_expand_the_low_base_into_a_tall_wall():
    _,layers=world();obstacle(layers,[.25,0,.9])
    assert layers.check_body([0,0,0]).valid
    obstacle(layers,[.25,0,.15])
    assert layers.check_body([0,0,0]).state==State.OCCUPIED


def test_crossbar_between_top_and_bottom_slices_is_detected():
    _,layers=world();obstacle(layers,[0,0,.7])
    query=layers.check_body([0,0,0])
    assert query.state==State.OCCUPIED and query.layer=='upper'


def test_upper_width_is_not_assumed_smaller_in_every_direction():
    body,layers=world()
    assert body.boxes[1].size[1]>body.boxes[0].size[1]
    obstacle(layers,[0,.26,.7])
    assert not layers.check_body([0,0,0]).valid


def test_an_unobserved_height_voxel_denies_the_whole_required_column():
    _,layers=world();s=layers.snapshot;free=s.free.copy()
    free[40,40,14]=False
    layers.update(Snapshot.create(s.occupied,free,s.origin,s.resolution,0,100,s.version))
    assert layers.check_body([0,0,0]).state==State.UNKNOWN
    assert all(p[2]==pytest.approx(.725) for p in layers.check_body([0,0,0]).missing_xyz)


def test_offset_body_template_anchor_can_lie_outside_the_part_itself():
    body=BodyModel([dict(center=[.8,.4,.5],size=[.2,.2,.2])],.04)
    occupied=np.zeros((80,80,24),bool);layers=LayeredMap(body)
    layers.update(Snapshot.create(occupied,~occupied,(-2,-2,0),(.05,)*3,0,100,
                                  Version(0,0,'camera',body.signature)))
    assert layers.check_body([0,0,.3]).valid


def test_pending_is_computation_state_and_never_motion_authority():
    _,layers=world();s=layers.snapshot;p=np.zeros_like(s.free);p[40,40,14]=True
    layers.update(Snapshot.create(s.occupied,s.free,s.origin,s.resolution,0,100,s.version,p))
    assert layers.check_body([0,0,0]).state==State.PENDING


def test_snapshot_copies_arrays_and_occupied_overrides_inconsistent_free():
    body,layers=world();s=layers.snapshot
    occupied=s.occupied.copy();free=s.free.copy();occupied[40,40,14]=True
    snap=Snapshot.create(occupied,free,s.origin,s.resolution,0,100,s.version)
    occupied[:]=False;free[:]=False
    assert snap.occupied[40,40,14] and not snap.free[40,40,14]
    with pytest.raises(ValueError):snap.occupied[:]=False


def test_expired_or_future_snapshot_is_not_reused():
    _,layers=world()
    assert layers.check_body([0,0,0],101).state==State.PENDING
    assert layers.check_body([0,0,0],-1).state==State.PENDING


def test_one_required_voxel_can_expire_before_other_map_evidence():
    _,layers=world();s=layers.snapshot;deadline=s.free_until.copy();deadline[40,40,14]=.2
    layers.update(Snapshot.create(s.occupied,s.free,s.origin,s.resolution,0,100,s.version,free_until=deadline))
    assert layers.check_body([0,0,0],.1).valid
    assert not layers.check_body([0,0,0],.3).valid


def test_mismatched_body_version_is_rejected():
    _,layers=world();s=layers.snapshot
    with pytest.raises(ValueError):layers.update(replace(s,version=replace(s.version,body='another-body')))


def test_incremental_layers_and_masks_equal_full_rebuild_after_add_clear_and_expiry():
    body,layers=world();rng=np.random.default_rng(400)
    for revision in range(1,7):
        s=layers.snapshot;occupied=s.occupied.copy();free=s.free.copy()
        # Move the changed block across interior and map boundaries.
        x,y=[(38,39),(1,2),(77,78),(40,42),(38,39),(1,2)][revision-1]
        occupied[x:x+2,y:y+2,8:16]=revision%2==1
        free[x:x+2,y:y+2,8:16]=revision%3!=0
        snap=Snapshot.create(occupied,free,s.origin,s.resolution,revision,100,
                             replace(s.version,revision=revision))
        layers.update(snap);reference=LayeredMap(body);reference.update(snap)
        for yaw in range(64):
            for box in body.boxes:
                assert np.array_equal(layers.free_masks[(box.name,yaw)],reference.free_masks[(box.name,yaw)])
        for pose in rng.uniform([-.8,-.8,-math.pi],[.8,.8,math.pi],(10,3)):
            assert layers.check_body(pose).state==reference.check_body(pose).state
    assert layers.stats()['incremental_updates']==6
    assert layers.stats()['mask_region_updates']>0


def test_geometry_epoch_change_invalidates_all_oriented_masks():
    _,layers=world();count=layers.mask_builds;s=layers.snapshot
    layers.update(replace(s,version=replace(s.version,geometry=1,revision=2)))
    assert layers.mask_builds==count+128


def test_cell_boundary_contact_is_conservatively_included():
    body=BodyModel([dict(center=[0,0,.5],size=[.2,.2,.2])],0)
    cells=body.footprint_cells(body.boxes[0],[0,0,0],[-.1,-.1],.1)
    assert (-1,0) in set(map(tuple,cells))
    assert (2,0) in set(map(tuple,cells))


def test_yaw_templates_cover_exact_footprints_with_arbitrary_subcell_phase():
    body,_=world();rng=np.random.default_rng(321)
    for bins in (32,64):
        cache=FootprintCache(body,.05,bins)
        for _ in range(100):
            pose=rng.uniform([-.5,-.5,-math.pi],[.5,.5,math.pi])
            for box in body.boxes:
                exact=set(map(tuple,body.footprint_cells(box,pose,[-2,-2],.05)))
                assert exact<=set(map(tuple,cache.cells(box,pose,[-2,-2])))


def test_random_sat_cells_match_independent_polygon_clipping_10000_cases():
    from femto_dev.stage2_body import clip_rectangle
    body,_=world();rng=np.random.default_rng(20261101);checked=0
    for _ in range(100):
        pose=rng.uniform([-.2,-.2,-math.pi],[.2,.2,math.pi]);c,s=np.cos(pose[2]),np.sin(pose[2])
        rot=np.array([[c,-s],[s,c]]);box=body.boxes[int(rng.integers(0,2))]
        actual=set(map(tuple,body.footprint_cells(box,pose,[-2,-2],.05)))
        for cell in rng.integers(25,55,size=(100,2)):
            low=np.array([-2.,-2.])+cell*.05
            square=low+np.array([[0,0],[.05,0],[.05,.05],[0,.05]])
            polygon=clip_rectangle((square-pose[:2])@rot,
                np.asarray(box.center[:2])-np.asarray(box.size[:2])/2-body.margin,
                np.asarray(box.center[:2])+np.asarray(box.size[:2])/2+body.margin)
            expected=False
            if len(polygon)>=3:
                area=abs(np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)))/2
                expected=area>1e-14
            assert (tuple(cell) in actual)==expected
            checked+=1
    assert checked==10000


def test_swept_envelope_finds_collision_between_free_endpoints():
    _,layers=world();obstacle(layers,[0,0,.15]);checker=SweptChecker(layers,execution())
    assert checker.assess([-.8,0,0]).valid and checker.assess([.8,0,0]).valid
    valid,query=checker.motion([-.8,0,0],[.12,0],1.6/.12)
    assert not valid and query.state==State.OCCUPIED


def test_rotation_checks_outer_corner_between_endpoints():
    body=BodyModel([dict(center=[0,0,.5],size=[.6,.2,.2])],0)
    occ=np.zeros((80,80,24),bool);free=np.ones_like(occ)
    layers=LayeredMap(body)
    layers.update(Snapshot.create(occ,free,(-2,-2,0),(.05,)*3,0,100,Version(0,0,'cam',body.signature)))
    obstacle(layers,[.20,.20,.5])
    assert layers.check_body([0,0,0]).valid and layers.check_body([0,0,math.pi/2]).valid
    assert not SweptChecker(layers,execution()).motion([0,0,0],[0,.3],math.pi/2/.3)[0]


def test_motion_qualification_covers_future_not_only_current_time():
    _,layers=world();s=layers.snapshot;layers.update(replace(s,valid_until_s=.1))
    valid,query=SweptChecker(layers,execution()).motion([0,0,0],[.12,0],.4)
    assert not valid and query.state==State.PENDING


def test_all_native_brakes_pass_in_fully_proven_world():
    _,layers=world();checker=SweptChecker(layers,execution())
    assert checker.certify_lease([0,0,0],[.06,.2],[.12,.3])


def test_braking_horizon_does_not_borrow_expired_evidence():
    _,layers=world();layers.update(replace(layers.snapshot,valid_until_s=.05))
    assert not SweptChecker(layers,execution()).certify_lease([0,0,0],[.12,.3],[0,0])


def test_planner_finds_long_straight_route_without_authorizing_motion():
    _,layers=world();checker=SweptChecker(layers,execution())
    route=Planner(checker).plan([-.6,0,0],[.6,0,0])
    assert route['complete'] and route['reason']=='straight_connection'
    assert np.linalg.norm(np.asarray(route['path'][-1])[:2]-[.6,0])<1e-8
    assert not route['motion_authority'] and route['route_certified']


def test_planner_stops_at_unknown_volume_and_does_not_modify_map():
    _,layers=world(free=False);checker=SweptChecker(layers,execution())
    before=layers.snapshot.free.copy()
    route=Planner(checker,wall_budget_s=.05).plan([0,0,0],[1,0,0])
    assert not route['complete'] and not route['commands']
    assert np.array_equal(before,layers.snapshot.free)


def test_planner_cannot_certify_an_unknown_start_already_at_goal():
    _,layers=world(free=False)
    route=Planner(SweptChecker(layers,execution())).plan([0,0,0],[0,0,0])
    assert not route['complete'] and not route['route_certified']


def test_search_edges_must_qualify_evidence_through_cumulative_route_time():
    _,layers=world();layers.update(replace(layers.snapshot,valid_until_s=.8))
    result=Planner(SweptChecker(layers,execution()),wall_budget_s=.2).plan([0,0,0],[.25,.02,.1])
    assert not result['complete']
    assert sum(result['durations_s'])<=.8


@pytest.mark.parametrize('invalid',[[float('nan'),0,0],[0,0,float('inf')]])
def test_invalid_pose_fails_closed(invalid):
    _,layers=world()
    with pytest.raises((ValueError,OverflowError)):layers.check_body(invalid)

