"""Full body-height collision indexing and equivalent sparse normal samples."""
from pathlib import Path
import numpy as np
import pytest
from femto_dev.navigation import depth_surface_samples
from rgbd_v2.depth_samples import sparse_surface_samples
from rgbdnav.contracts import base_from_optical,RGBDFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.height_slices import HeightSliceIndex


@pytest.mark.parametrize('stride',[3,6,9])
def test_sparse_normal_locations_values_and_validity_match_full_grid(stride):
    camera=dict(K=[[50.,0,40.],[0,50.,32.],[0,0,1.]],pixel_center_offset=.5,
                mount_position_base_m=[.13,0,.98],pitch_down_deg=20.)
    u,v=np.meshgrid(np.arange(80),np.arange(64));depth=(1.+u*.0003+v*.0001).astype(np.float32)
    depth[np.random.default_rng(3).random(depth.shape)<.03]=np.nan
    old=depth_surface_samples(depth,camera,base_from_optical(camera),stride)
    new=sparse_surface_samples(depth,camera,base_from_optical(camera),stride)
    assert len(old[0])>10
    assert old[0].shape==new[0].shape and np.allclose(old[0],new[0],atol=1e-12,rtol=0)
    assert np.allclose(old[1],new[1],atol=1e-10,rtol=0)


def test_collision_index_omits_only_irrelevant_heights_and_keeps_original_depth():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_depth_v2_calibrated_proxy_v3.json')
    c['mapping']['extent_m']=4.;c['camera'].update(width=1,height=2,K=[[10.,0,.5],[0,10.,1.5],[0,0,1.]],mount_position_base_m=[0,0,0],pitch_down_deg=0.)
    g=DepthV2EvidenceMap(c);depth=np.ones((2,1),np.float32)
    f=RGBDFrame(np.zeros((2,1,3),np.uint8),depth,0.,0.,0.,0)
    g.integrate(f,np.zeros(3))
    assert g.full_return_stats['valid_return_points']==2 and g.height_slices.stats()['points']==1
    assert np.array_equal(g.sources[0].depth,depth)
    assert g.height_slices.project(.02,.24)['complete']
    assert not g.height_slices.project(-.01,.01)['complete']
    assert not g.full_return_stats['uncertainty_volume_preserved']
    assert g.full_return_stats['uncertainty_volume_preserved_in_collision_domain']


def test_error_crossing_body_height_is_retained_as_uncertainty():
    index=HeightSliceIndex([0,0,-.05],[.05]*3,(20,20,24),covered_height_bands=[(.02,.24),(.265,1.035)])
    index.add([[.025,.025,0.]],[[.001,.001,.03]],1,0.)
    band=index.project(.02,.24)
    assert not band['measured'].any() and band['uncertain'][0,0] and band['complete']
    assert not index.project(0.,1.15)['complete']
