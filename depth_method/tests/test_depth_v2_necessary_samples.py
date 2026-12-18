"""Negative sampling cannot replace the complete convex-volume certificate."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import rgbd_v2.pixel_volume as pixels
from test_depth_v2_source_prefilter import grid,prism


def prove(vertices,depth,enabled,matrix=None):
    g=grid([])
    return pixels.convex_volume_pixel_proof(vertices,np.eye(4) if matrix is None else matrix,
        depth,g.camera,g.p,enabled)


@pytest.mark.parametrize('value',[np.nan,.8])
def test_unsampled_interior_hole_or_obstacle_still_requires_full_clipping(value):
    vertices=prism(-.1,-.1,1.,.2);depth=np.full((64,64),2.5,np.float32)
    assert prove(vertices,depth,False) and prove(vertices,depth,True)
    depth[30,30]=value
    assert not prove(vertices,depth,False) and not prove(vertices,depth,True)


@pytest.mark.parametrize('value',[np.nan,.8])
def test_impossible_centroid_pixel_rejects_before_expensive_clipping(monkeypatch,value):
    vertices=prism(-.1,-.1,1.,.2);depth=np.full((64,64),2.5,np.float32);depth[32,32]=value
    assert not prove(vertices,depth,False)
    def unexpected(*args):raise AssertionError('An impossible source reached full clipping')
    monkeypatch.setattr(pixels,'pixel_cell_depth_bounds',unexpected)
    assert not prove(vertices,depth,True)


@pytest.mark.parametrize('seed',range(4))
def test_random_convex_volumes_and_depth_holes_match_complete_predicate(seed):
    rng=np.random.default_rng(seed);counts={False:0,True:0}
    for _ in range(80):
        vertices=prism(-.06,-.06,-.06,.12)@Rotation.from_euler('xyz',rng.uniform(-.5,.5,3)).as_matrix().T
        vertices+=rng.uniform([-.6,-.6,.4],[.6,.6,2.5])
        depth=np.full((64,64),rng.uniform(.6,2.8),np.float32)
        depth[rng.random(depth.shape)<.001]=np.nan
        original=prove(vertices,depth,False);optimized=prove(vertices,depth,True)
        assert original==optimized;counts[original]+=1
    assert counts[True]>0 and counts[False]>0
