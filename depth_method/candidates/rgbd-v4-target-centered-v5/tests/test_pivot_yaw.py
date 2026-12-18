import math
import numpy as np
import pytest

from femto_dev.navigation import load_development,NativeAdapter,depth_surface_pyramid
from femto_dev.pivot_yaw import fit_rgb_pivot_yaw,rotation
from femto_dev.stationary_yaw import register_stationary_depth_pair
from femto_dev.three_stage import NativeMotionOdometry
from rgbdnav.contracts import base_from_optical


def projection_pair(angle,offset=(.13,0.,.98)):
    c=load_development();adapter=NativeAdapter(c);k=adapter.kr.copy();k[:2,2]-=.5
    camera=dict(c['camera'],pitch_down_deg=c['development']['rgb']['pitch_down_deg'],mount_position_base_m=offset)
    ext=base_from_optical(camera);rng=np.random.default_rng(441)
    h,w=c['development']['rgb']['height'],c['development']['rgb']['width']
    pixels=rng.uniform([w*.2,h*.2],[w*.8,h*.8],(300,2))
    rays=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(k).T
    world=(rays*rng.uniform(1.,8.,(len(rays),1)))@ext[:3,:3].T+ext[:3,3]
    current=(world@rotation(angle)-ext[:3,3])@ext[:3,:3]
    image=current@k.T;image=image[:,:2]/image[:,2,None]
    return pixels,image,k,ext,c,(h,w)


@pytest.mark.parametrize('angle',[-.12,-.06,0.,.06,.12])
@pytest.mark.parametrize('offset',[(.13,0.,.98),(.11,-.08,.98)])
def test_exact_pivot_geometry_accounts_for_offset_and_sign(angle,offset):
    old,current,k,ext,c,shape=projection_pair(angle,offset)
    result=fit_rgb_pivot_yaw(old,current,k,ext,yaw_limit=.145,geometry=c['geometry'],image_shape=shape)
    assert result is not None and result[0]==pytest.approx(angle,abs=1e-6)
    assert not result[2]['metric_depth_inferred'] and not result[2]['translation_estimated']


def test_wrong_pixel_correspondences_do_not_supply_rotation():
    old,current,k,ext,c,shape=projection_pair(.06)
    current=current[np.random.default_rng(30).permutation(len(current))]
    assert fit_rgb_pivot_yaw(old,current,k,ext,yaw_limit=.145,geometry=c['geometry'],image_shape=shape) is None


def test_yaw_outside_physical_bound_is_rejected():
    old,current,k,ext,c,shape=projection_pair(.30)
    assert fit_rgb_pivot_yaw(old,current,k,ext,yaw_limit=.05,geometry=c['geometry'],image_shape=shape) is None


def test_horizon_only_bearings_are_unobservable():
    old,current,k,ext,c,shape=projection_pair(.06)
    rays=np.c_[np.ones(100),np.linspace(-.5,.5,100),np.zeros(100)]@ext[:3,:3]
    image=rays@k.T;pixels=image[:,:2]/image[:,2,None]
    assert fit_rgb_pivot_yaw(pixels,pixels,k,ext,yaw_limit=.145,geometry=c['geometry'],image_shape=shape) is None


def test_concentrated_bearings_do_not_pass_spread_gate():
    old,current,k,ext,c,shape=projection_pair(.06)
    old=old[:1].repeat(100,axis=0);current=current[:1].repeat(100,axis=0)
    assert fit_rgb_pivot_yaw(old,current,k,ext,yaw_limit=.145,geometry=c['geometry'],image_shape=shape) is None


def test_rgb_fallback_needs_opt_in_stationary_constraint_and_matching_reference():
    c=load_development();odo=NativeMotionOdometry(c,NativeAdapter(c))
    assert odo.stationary_rgb_yaw(None,0.,.145) is None
    odo.allow_stationary_rgb_yaw=True
    assert odo.stationary_rgb_yaw(None,0.,.145) is None
    odo.stationary_rotation=True
    assert odo.stationary_rgb_yaw(None,0.,.145) is None


def test_thin_observed_surface_densifies_without_changing_match_thresholds():
    c=load_development();cam=c['camera'];ext=base_from_optical(cam)
    v,u=np.mgrid[:cam['height'],:cam['width']];k=np.asarray(cam['K'])
    rays=np.stack(((u+.5-k[0,2])/k[0,0],(v+.5-k[1,2])/k[1,1],np.ones(u.shape)),axis=-1)@ext[:3,:3].T
    z=(1.8-ext[0,3])/rays[:,:,0]
    # Narrow, measured wall strip: sparse sampling has fewer than 50 points.
    z[(u<180)|(u>187)|(v<150)|(v>300)]=np.nan
    surface=depth_surface_pyramid(z,cam,ext);info={}
    fit=register_stationary_depth_pair(surface,surface,yaw_limit=.145,diagnostics=info)
    assert fit is not None and fit[1]>=50 and fit[2]<=.015
    assert info['sample_stride']<6 and len(info['density_attempts'])>1
    assert info['normals_computed_once_per_observation']
