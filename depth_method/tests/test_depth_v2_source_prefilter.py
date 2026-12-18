"""Visibility pruning preserves the exact original depth-proof decisions."""
from types import SimpleNamespace
import numpy as np
import pytest
import rgbd_v2.pixel_volume as pixels
from rgbd_v2.proof_cache import VolumeProofCache


def prism(x=0.,y=0.,z=1.,size=.1):
    return np.array([[a,b,c] for a,b in [(x,y),(x+size,y),(x+size,y+size),(x,y+size)] for c in [z,z+size]])


def grid(entries):
    camera=dict(K=[[40.,0,32.],[0,40.,32.],[0,0,1]],pixel_center_offset=.5,depth_min_m=.25,depth_max_m=3.)
    settings=dict(source_volume_proof_mode='pixel_cell_clipped_convex_volume',weak_source_proof_cache=True)
    return SimpleNamespace(archive=entries,camera=camera,p=dict(integration_max_depth_m=2.88,
        depth_error_constant_m=.001,depth_error_quadratic_m=.0001,free_age_s=3.),
        dev=dict(static_memory_max_s=120.,static_pose_budget_m=.025,static_min_observations=2),
        config={'development':{'stage2_navigation':{'depth_v2':settings}}},geometry_epoch=0)


def entry(sequence,matrix=None,stamp=None,budget=0.,depth=None):
    if depth is None:depth=np.full((64,64),2.5,np.float32)
    depth.setflags(write=False)
    return (sequence*.1 if stamp is None else stamp,budget,sequence,np.eye(4) if matrix is None else matrix,depth)


def compare(g,vertices,stamp=20.,budget=.01):
    settings=g.config['development']['stage2_navigation']['depth_v2']
    settings['batched_source_frustum_prefilter']=False;old=VolumeProofCache().certify(g,vertices,stamp,budget)
    settings['batched_source_frustum_prefilter']=True;new=VolumeProofCache().certify(g,vertices,stamp,budget)
    assert new['valid']==old['valid'] and new['witnesses']==old['witnesses']
    assert new['qualification']==old['qualification']
    return old,new


@pytest.mark.parametrize('translation',[[0,0,0],[0,0,-5],[10,0,0],[0,10,0],[0,0,4]])
def test_frustum_and_depth_range_rejections_match_the_original_kernel(translation):
    matrix=np.eye(4);matrix[:3,3]=translation
    g=grid([entry(0,matrix),entry(1,matrix)])
    old,new=compare(g,prism())
    assert old['valid'] is (translation==[0,0,0])


def test_duplicate_sequence_is_consumed_before_frustum_pruning():
    invisible=np.eye(4);invisible[2,3]=-5
    g=grid([entry(0),entry(1),entry(1,invisible)])
    old,_=compare(g,prism())
    assert not old['valid'] and len(old['witnesses'])==1


@pytest.mark.parametrize('change',[dict(stamp=-200.),dict(budget=.1)])
def test_visible_but_stale_or_unqualified_sources_cannot_be_used(change):
    g=grid([entry(0),entry(1,**change)])
    old,_=compare(g,prism())
    assert not old['valid']


def test_single_recent_source_qualification_is_unchanged():
    g=grid([entry(0,stamp=19.5)])
    old,_=compare(g,prism())
    assert old['valid'] and old['qualification']=='recent'


def test_most_invisible_sources_do_not_reach_the_expensive_pixel_kernel(monkeypatch):
    invisible=np.eye(4);invisible[2,3]=-5
    g=grid([entry(0),entry(1)]+[entry(i,invisible) for i in range(2,82)])
    original=pixels.convex_volume_pixel_proof;calls=[0]
    def measured(*args):calls[0]+=1;return original(*args)
    monkeypatch.setattr(pixels,'convex_volume_pixel_proof',measured)
    settings=g.config['development']['stage2_navigation']['depth_v2']
    settings['batched_source_frustum_prefilter']=False;old=VolumeProofCache().certify(g,prism(),20.,.01);old_calls=calls[0]
    calls[0]=0;settings['batched_source_frustum_prefilter']=True
    new=VolumeProofCache().certify(g,prism(),20.,.01)
    assert old['valid'] and new['valid'] and old['witnesses']==new['witnesses']
    assert old_calls==82 and calls[0]==2


def test_random_camera_poses_and_depth_holes_preserve_proof_results():
    rng=np.random.default_rng(17);depth=np.full((64,64),2.5,np.float32)
    depth[rng.random(depth.shape)<.002]=np.nan;entries=[entry(0,depth=depth),entry(1,depth=depth)]
    for sequence in range(2,22):
        yaw=rng.uniform(-np.pi,np.pi);c,s=np.cos(yaw),np.sin(yaw);matrix=np.eye(4)
        matrix[:2,:2]=[[c,-s],[s,c]];matrix[:3,3]=rng.uniform([-.7,-.7,-.8],[.7,.7,.8])
        entries.append(entry(sequence,matrix,depth=depth))
    g=grid(entries)
    for _ in range(35):
        x,y=rng.uniform(-1.,1.,2);z=rng.uniform(.2,2.7)
        compare(g,prism(x,y,z,float(rng.uniform(.01,.12))))
