"""A batch envelope accepts a superset; failures retain every native branch."""
import numpy as np
import pytest
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.occupied_refinement import raster_envelopes
from test_depth_v2_forward_handoff import verified_config
from test_depth_v2_traversability import source


def fixture():
    c=verified_config();c['mapping']['extent_m']=4.;s=c['development']['stage2_navigation']['depth_v2'];s['direct_cover_budget_s']=5.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    depth=source(g,0);depth.setflags(write=True);depth[:]=2.8;depth.setflags(write=False)
    x=DepthV2Checker(g,s);x.anchor=np.zeros(3)
    return g,x


def add_obstacle(g,point):
    p=np.asarray([point]);e=np.full((1,3),.001);g.height_slices.add(p,e,1,0.)
    ids,low,high=raster_envelopes(p-e,p+e,g.resolution,np.r_[g.origin,g.p['z_min_m']],np.array(g.occupied.shape))
    g.occupied.ravel()[ids]=True;g.occupied_envelopes.add(ids,low,high,1)
    g.complete_envelope_slice_revision=g.height_slices.revision;g.revision+=1


def test_native_all_braking_branches_can_share_a_complete_free_envelope():
    g,x=fixture()
    assert x.certify_native_lease([.8,0,0],[0,0],[.12,0])
    assert x.last_report['assessment_mode']=='complete_native_batch_envelope_cover'
    add_obstacle(g,[.9,0,.7])
    assert not x.certify_native_lease([.8,0,0],[0,0],[.12,0])


def test_extra_space_in_an_envelope_does_not_reject_a_safe_individual_sweep():
    g,x=fixture();pose=np.array([.8,0,np.pi/4]);g.current_pose=pose.copy()
    add_obstacle(g,[1.18,-.35,.1])
    assert not x.batch_envelope_cover([pose],.4,.001)
    assert x.certify_native_lease(pose,[0,0],[0,.1])


def test_unknown_departure_is_never_accepted_by_a_batch_envelope():
    g,x=fixture();g.archive=[]
    assert not x.certify_native_lease([.8,0,0],[0,0],[.12,0])


def test_rotation_inside_fixed_disk_needs_no_unoccupied_aabb_corners(monkeypatch):
    g,x=fixture();poses=np.array([[0,0,yaw] for yaw in np.linspace(0,np.pi/2,41)])
    g.complete_envelope_slice_revision=g.height_slices.revision
    monkeypatch.setattr(x.direct_cover,'assess',lambda *a,**kw:pytest.fail('No depth required beyond supplied body union'))
    assert x.batch_envelope_cover(poses,.4,.001)
    add_obstacle(g,[.25,0,.1])
    assert not x.batch_envelope_cover(poses,.4,.001)


def test_oriented_batch_avoids_world_aabb_space_outside_every_required_body():
    g,x=fixture();pose=np.array([.8,0,np.pi/4]);g.current_pose=pose.copy()
    add_obstacle(g,[1.18,-.35,.1])
    assert not x.batch_envelope_cover([pose],.4,.001)
    x.v2['oriented_native_batch_envelopes']=True
    assert x.batch_envelope_cover([pose],.4,.001)
    assert x.last_report['batch_cover_orientation_rad']==pose[2]
    add_obstacle(g,[.8,0,.1])
    assert not x.batch_envelope_cover([pose],.4,.001)
