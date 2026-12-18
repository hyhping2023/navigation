"""Target depth can correct foreground association without changing laser maps."""
from pathlib import Path
from types import SimpleNamespace
import copy

import numpy as np
import pytest

from rgbnav.background_perception import BackgroundPerception
from rgbnav.contracts import load_config,Observation
from rgbnav.laser_bearing_targets import LaserBearingLandmark
from rgbnav.lidar_map import LidarMap
from rgbnav.target_depth import TargetDepthPerception,masked_depth_estimate
from test_laser_bearings import view


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


class Depth:
    def __init__(self,value=3.):self.calls=0;self.value=value
    def predict(self,rgb):self.calls+=1;return np.full(rgb.shape[:2],self.value,np.float32)


class Detector:
    def __init__(self,targets):self.targets=targets
    def detect(self,*args):return copy.deepcopy(self.targets)
    def detect_tracked(self,*args):return copy.deepcopy(self.targets)


def mask():
    m=np.zeros((480,640),bool);m[170:240,270:370]=True;return m


@pytest.mark.parametrize('targets',[[],[dict(mask=mask(),score=.99,tracking_only=True)],
    [dict(mask=mask(),score=.1)]])
def test_no_positive_class_mask_means_zero_depth_inferences(targets):
    c=config();depth=Depth();wrapper=TargetDepthPerception(c,Detector(targets),depth)
    wrapper.detect(np.zeros((480,640,3),np.uint8),'stove')
    wrapper.detect_tracked(np.zeros((480,640,3),np.uint8),'stove',{})
    assert depth.calls==0 and wrapper.depth_calls==0


def test_multiple_class_masks_share_one_full_calibrated_rgb_inference():
    c=config();depth=Depth();wrapper=TargetDepthPerception(c,Detector([
        dict(mask=mask(),score=.95),dict(mask=np.roll(mask(),100,axis=1),score=.9)]),depth)
    result=wrapper.detect(np.zeros((480,640,3),np.uint8),'stove')
    assert depth.calls==1 and len(result)==2
    for d in result:
        assert d['target_depth']['accepted']
        assert d['target_depth']['median_z_m']==3.
        assert not np.isfinite(d['target_depth_m'][~d['mask']]).any()


def test_foreground_background_pixels_cannot_supply_target_depth():
    c=config();m=mask();depth=np.ones(m.shape,np.float32);depth[m]=3.5
    packet,selected=masked_depth_estimate(depth,m,c)
    assert packet['median_z_m']==3.5 and packet['camera_xyz'][2]==3.5
    assert np.isnan(selected[~m]).all()
    packet,_=masked_depth_estimate(np.full(m.shape,np.nan),m,c)
    assert not packet['accepted']


def attach(c,g,d,point):
    optical=g.map_from_camera[:3,:3].T@(np.asarray(point)-g.map_from_camera[:3,3])
    depth=np.full((480,640),optical[2],np.float32)
    packet,selected=masked_depth_estimate(depth,d['mask'],c)
    return dict(d,target_depth=packet,target_depth_m=selected)


def test_far_target_depth_replaces_old_near_support_and_rejects_that_plane():
    c=config();target=LaserBearingLandmark(c);point=(3.5,.35,.9)
    for t in (0.,.5,1.):
        g,d=view(c,0.,t,point=point);target.update([d],g,t)
    assert target.confirmed(1.) and target.center[0]<1.6
    for t in (1.5,2.):
        g,d=view(c,0.,t,point=point);target.update([attach(c,g,d,point)],g,t)
    assert target.object_position_verified
    assert target.center[:2]==pytest.approx(point[:2],abs=.02)
    assert target.position_kind=='SAM_mask_depth_with_C1_localization'
    assert target.support_front(g,2.) is None  # The1.5m island remains an obstacle, not stove support.
    saved=target.center.copy()
    g,d=view(c,0.,2.5,point=point);target.update([d],g,2.5)
    assert target.center==pytest.approx(saved)  # A depth miss cannot drag it back to the island.


def test_asynchronous_depth_uses_capture_camera_and_time():
    c=config();g,d=view(c,0.,1.,point=(3.,.35,.9));depth=Depth();wrapper=TargetDepthPerception(c,Detector([d]),depth)
    target=LaserBearingLandmark(c);grid=LidarMap(c)
    worker=BackgroundPerception(wrapper,SimpleNamespace(score=lambda *args:None))
    try:
        assert worker.submit(Observation(np.zeros((480,640,3),np.uint8),1.),g,'stove',grid,detect=True,semantic=False)
        worker.future.result();worker.consume(target,grid,1.2,.7)
        proof=target.last_target_depth
        assert proof['source_time_s']==1.
        assert np.asarray(proof['source_camera'])==pytest.approx(g.map_from_camera)
        assert proof['point_map_xyz']==pytest.approx(g.map_from_camera[:3,:3]@np.asarray(proof['camera_xyz'])+g.map_from_camera[:3,3])
        assert depth.calls==1
    finally:worker.reset();worker.executor.shutdown()


def test_target_overlay_never_changes_laser_obstacles_or_known_space():
    c=config();grid=LidarMap(c);g,_=view(c,0.,0.);g.lidar_diagnostics={'accepted':True};grid.update(g,0.)
    before={name:getattr(grid,name).copy() for name in grid.FIELDS};layers=tuple(a.copy() for a in grid.layers())
    grid.set_target_estimate(dict(source_time_s=0.,point_map_xyz=[3.,0.,.8],uncertainty_m=.2))
    snapshot=grid.snapshot();assert snapshot['target_localization_score'].max()>0.
    assert all(np.array_equal(v,getattr(grid,k)) for k,v in before.items())
    assert all(np.array_equal(x,y) for x,y in zip(layers,grid.layers()))
    grid.set_target_estimate(dict(source_time_s=-1.,point_map_xyz=[0.,0.,0.],uncertainty_m=.1))
    assert grid.target_estimate['point_map_xyz']==[3.,0.,.8]
    grid.reset();assert grid.target_estimate is None


def test_target_outside_current_grid_extends_only_unknown_cells():
    c=config();grid=LidarMap(c);grid.seen[10:20,10:20]=1.;grid.log_odds[10:20,10:20]=4.
    cells=np.indices(grid.seen.shape).transpose(1,2,0);world=grid.xy(cells)
    known,occupied=(x.copy() for x in grid.layers())
    grid.set_target_estimate(dict(source_time_s=1.,point_map_xyz=[8.,0.,.8],uncertainty_m=.2))
    new=grid.cells(world);after=grid.layers()
    assert np.array_equal(known,after[0][new[:,:,0],new[:,:,1]])
    assert np.array_equal(occupied,after[1][new[:,:,0],new[:,:,1]])
    assert not after[0][tuple(grid.cells([8.,0.]))]


def test_one_verified_coplanar_center_handoff_retires_large_provisional_bias():
    from rgbnav.practical_navigator import PracticalNavigator
    c=config();nav=PracticalNavigator(c);nav.precision_quality_good=True
    nav.practical_phase='travel';nav.parking=True;nav.goal=np.array([.5,0.,0.])
    old=dict(center_xy=np.array([1.,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.,geometry_ready=True)
    front=dict(old,center_xy=np.array([1.,.35]),center_source='verified_RGB_position_projected_to_C1_support')
    nav.axis_anchor=copy.deepcopy(old);nav.laser_support_installed=True;nav.verified_range_seen=True
    target=SimpleNamespace(confirmed=lambda t:True,center=np.array([1.2,.35,.8]),object_position_verified=True,
        support_front=lambda *args:copy.deepcopy(front))
    for t in (1.,1.1):nav.refresh_laser_support(None,target,t)
    assert nav.verified_axis_handoffs==1 and nav.goal is None
    assert nav.axis_anchor['center_xy']==pytest.approx([1.,.35])
    assert nav.practical_geometry_replans==1
    front['center_xy'][1]+=.005
    for t in (2.,2.1):nav.refresh_laser_support(None,target,t)
    assert nav.verified_axis_handoffs==1 and nav.practical_geometry_replans==1


@pytest.mark.parametrize('field,value',[('use_for_occupancy',True),('minimum_valid_fraction',0.),
    ('confirmation_observations',1),('minimum_uncertainty_m',float('nan'))])
def test_invalid_target_depth_contract_is_rejected(tmp_path,field,value):
    c=config();c['target_depth'][field]=value;p=tmp_path/'bad.json';p.write_text(__import__('json').dumps(c))
    with pytest.raises(ValueError):load_config(p)
