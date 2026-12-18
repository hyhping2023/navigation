"""Async visual evidence stays at capture pose; tracking loss revokes rays."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rgbnav.contracts import load_config,Observation
from rgbnav.geometry import base_from_camera
from rgbnav.continuous_policy import ContinuousPolicy
from rgbnav.background_perception import BackgroundPerception
from rgbnav.curvature_targets import BearingLandmark
from rgbnav.lidar_contracts import LidarGeometry


def config():
    cfg=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    cfg['curvature']['async_target_updates']=False
    return cfg


def geometry(cfg,stamp,y=0.,tracked=True):
    theta=np.arange(500)*2*np.pi/500
    direction=np.column_stack((np.cos(theta),np.sin(theta)))
    origin=np.array([.2,y]);distance=np.full(500,np.inf)
    for axis in (0,1):
        for wall in (-2.,2.):
            with np.errstate(divide='ignore',invalid='ignore'):
                t=(wall-origin[axis])/direction[:,axis]
            distance=np.minimum(distance,np.where(t>0.,t,np.inf))
    base=np.eye(4);base[1,3]=y
    return LidarGeometry(tracked=tracked,map_from_base=base,map_from_camera=base@base_from_camera(cfg['camera']),
        depth_m=np.full((480,640),1.5,np.float32),inliers=300,source='rgb_lidar_icp',
        lidar_points=np.column_stack((direction*distance[:,None],np.zeros(500))),lidar_time_s=stamp,
        lidar_diagnostics={'accepted':tracked,'inliers':300,'rmse_m':.006,'condition':2.})


class Models:
    def __init__(self):
        self.mask=np.zeros((480,640),bool);self.mask[180:300,270:370]=True
    def detect(self,rgb,category):return [dict(mask=self.mask,score=.95)]
    def score(self,rgb,category):return np.array([.2,.3,.2])


class Navigator:
    command_epoch='source-ledger-test'
    path=np.empty((0,2))
    def reset(self):pass
    def step(self,*args):return dict(command_vw=[0.,0.],terminal=False)


def test_async_mask_source_survives_consumption_without_becoming_current_overlay(tmp_path):
    cfg=config();models=Models();source=geometry(cfg,1.)
    current=geometry(cfg,1.2,y=.2)
    backend=SimpleNamespace(reset=lambda:None,step=lambda obs:current)
    policy=ContinuousPolicy(cfg,backend,models,models,tmp_path)
    policy.navigator=Navigator();policy.reset('sink')
    worker=BackgroundPerception(models,models);policy.background=worker
    try:
        policy.last_perception=policy.last_semantic=1.2
        assert worker.submit(Observation(np.zeros((480,640,3),np.uint8),1.),source,'sink',
            policy.grid,detect=True,semantic=False)
        worker.future.result()
        policy.step(Observation(np.zeros((480,640,3),np.uint8),1.2))
        with np.load(tmp_path/'episode_001_sink/frame_000000.npz') as data:
            assert data['source_visual_valid']
            assert float(data['source_visual_time_s'])==1.
            assert np.array_equal(data['source_visual_mask'],models.mask)
            assert data['source_visual_camera']==pytest.approx(source.map_from_camera)
            assert not np.allclose(data['source_visual_camera'],current.map_from_camera)
            assert not data['mask'].any()
    finally:
        worker.reset();worker.executor.shutdown()


def test_visual_evidence_owns_copies_and_reset_drops_previous_instruction():
    cfg=config();target=BearingLandmark(cfg);models=Models();geo=geometry(cfg,1.)
    expected=geo.map_from_camera.copy()
    target.record_visual(models.mask,geo,1.,'depth_associated_RGB')
    models.mask[:]=False;geo.map_from_camera[:]=0.
    saved=target.visual_snapshot()
    assert saved['source_visual_mask'].sum()==12000
    assert saved['source_visual_camera']==pytest.approx(expected)
    target.reset();assert not target.visual_snapshot()['source_visual_valid']


def test_policy_tracking_loss_revokes_current_ray_permission_without_erasing_map(tmp_path):
    cfg=config();models=Models();state={'geo':geometry(cfg,0.)}
    backend=SimpleNamespace(reset=lambda:None,step=lambda obs:state['geo'])
    policy=ContinuousPolicy(cfg,backend,models,models,tmp_path)
    policy.navigator=Navigator();policy.reset('sink')
    policy.last_perception=policy.last_semantic=1.
    rgb=np.zeros((480,640,3),np.uint8)
    policy.step(Observation(rgb,0.))
    state['geo']=geometry(cfg,.1,y=.05);policy.step(Observation(rgb,.1))
    assert policy.grid.ray_refinement.prior() is not None
    before=policy.grid.log_odds.copy();revision=policy.grid.revision
    state['geo']=geometry(cfg,.2,y=.05,tracked=False);policy.step(Observation(rgb,.2))
    assert policy.grid.ray_refinement.current is None
    assert policy.grid.revision==revision and np.array_equal(policy.grid.log_odds,before)
    with np.load(tmp_path/'episode_001_sink/frame_000002.npz') as data:
        assert not data['ray_refinement_current_valid']
    state['geo']=geometry(cfg,.3,y=.1);policy.step(Observation(rgb,.3))
    assert policy.grid.ray_refinement.current.time==.3
