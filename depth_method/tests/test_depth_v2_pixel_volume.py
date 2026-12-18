"""Pixel-volume bounds checked against independent linear programming."""
import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from rgbd_v2.pixel_volume import pixel_cell_depth_bounds,convex_volume_pixel_proof
from femto_dev.stage2_required_volume import convex_volume_depth_proof
from rgbdnav.contracts import base_from_optical,transform


CAMERA=dict(K=[[40.,0,16.],[0,40.,16.],[0,0,1.]],pixel_center_offset=.5,
            depth_min_m=.25,depth_max_m=2.88,width=32,height=32,
            mount_position_base_m=[.13,0,.98],pitch_down_deg=20.)
SETTINGS=dict(integration_max_depth_m=2.88,depth_error_constant_m=.001,depth_error_quadratic_m=.0001)


def prism(low,high):
    x0,y0,z0=low;x1,y1,z1=high
    return np.array([[x,y,z] for x,y in [(x0,y0),(x1,y0),(x1,y1),(x0,y1)] for z in [z0,z1]])


@pytest.mark.parametrize('seed',range(4))
def test_clipped_depth_maxima_match_independent_linear_program(seed):
    rng=np.random.default_rng(seed)
    vertices=prism([-.06,-.05,-.04],[.06,.05,.04])@Rotation.from_euler('xyz',rng.uniform(-.5,.5,3)).as_matrix().T
    vertices+=rng.uniform([-.04,-.04,.7],[.04,.04,1.2])
    xx,yy=np.meshgrid(np.arange(11,20),np.arange(11,20));xx=xx.ravel();yy=yy.ravel()
    bounds=pixel_cell_depth_bounds(vertices,xx,yy,CAMERA);hull=ConvexHull(vertices).equations
    for x,y,result in zip(xx,yy,bounds):
        ul=(x-16)/40;ur=(x+1-16)/40;vl=(y-16)/40;vr=(y+1-16)/40
        matrix=np.vstack((hull[:,:3],[-1,0,ul],[1,0,-ur],[0,-1,vl],[0,1,-vr]))
        rhs=np.r_[-hull[:,3],np.zeros(4)]
        oracle=linprog([0,0,-1],A_ub=matrix,b_ub=rhs,bounds=[(None,None)]*3,method='highs')
        if oracle.success:
            assert np.isfinite(result) and result>=oracle.x[2]-1e-8
            assert result<=oracle.x[2]+1e-6
        else:assert not np.isfinite(result)


def test_oblique_free_floor_volume_is_not_rejected_by_unrelated_pixel_minimum():
    camera=dict(CAMERA,K=[[147.80166891254424,0,256.],[0,147.80166891254424,256.],[0,0,1.]],width=512,height=512)
    matrix=base_from_optical(camera);u,v=np.meshgrid(np.arange(512)+.5,np.arange(512)+.5)
    rays=np.stack(((u-256)/147.80166891254424,(v-256)/147.80166891254424,np.ones_like(u)),axis=-1)
    directions=rays@matrix[:3,:3].T
    with np.errstate(divide='ignore'):depth=(-matrix[2,3]/directions[:,:,2]).astype(np.float32)
    depth[(depth<.25)|(depth>2.88)]=np.nan
    vertices=prism([.5,-.025,.02],[.55,.025,.05]);inverse=np.linalg.inv(matrix)
    assert convex_volume_pixel_proof(vertices,inverse,depth,camera,SETTINGS)
    # This fixture records the former minimum/maximum mismatch explicitly.
    assert not convex_volume_depth_proof(vertices,inverse,depth,camera,SETTINGS)


def test_invalid_source_pixel_and_closer_obstacle_still_deny_the_volume():
    vertices=prism([-.05,-.05,.7],[.05,.05,.8]);depth=np.ones((32,32),np.float32)
    assert convex_volume_pixel_proof(vertices,np.eye(4),depth,CAMERA,SETTINGS)
    depth[16,16]=np.nan
    assert not convex_volume_pixel_proof(vertices,np.eye(4),depth,CAMERA,SETTINGS)
    depth[:]=.75
    assert not convex_volume_pixel_proof(vertices,np.eye(4),depth,CAMERA,SETTINGS)


def test_out_of_view_unknown_volume_still_has_no_proof():
    vertices=prism([-.5,-.05,.7],[-.4,.05,.8])
    assert not convex_volume_pixel_proof(vertices,np.eye(4),np.ones((32,32)),CAMERA,SETTINGS)


def test_unrelated_rectangle_corner_is_not_required_but_intersected_unknown_is():
    vertices=prism([-.06,-.06,.7],[.06,.06,.8])@Rotation.from_euler('z',np.pi/4).as_matrix().T
    k=np.array(CAMERA['K']);uv=vertices[:,:2]/vertices[:,2,None]*np.diag(k)[:2]+k[:2,2]-.5
    low=np.floor(np.nextafter(uv.min(0),-np.inf)).astype(int);high=np.ceil(np.nextafter(uv.max(0),np.inf)).astype(int)
    xx,yy=np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1))
    bounds=pixel_cell_depth_bounds(vertices,xx,yy,CAMERA)
    inactive=np.flatnonzero(~np.isfinite(bounds));active=np.flatnonzero(np.isfinite(bounds))
    assert len(inactive)>0 and len(active)>0
    depth=np.ones((32,32),np.float32)
    depth[yy.ravel()[inactive[0]],xx.ravel()[inactive[0]]]=np.nan
    assert convex_volume_pixel_proof(vertices,np.eye(4),depth,CAMERA,SETTINGS)
    depth[yy.ravel()[active[0]],xx.ravel()[active[0]]]=np.nan
    assert not convex_volume_pixel_proof(vertices,np.eye(4),depth,CAMERA,SETTINGS)
