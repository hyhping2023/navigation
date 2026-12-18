"""Regression boundaries for depthless target continuation and motion fitting."""
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
from femto_dev.navigation import NativeAdapter
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from femto_dev.three_stage import fit_depth_se2_clouds
from rgbd_v3.bearing_guidance import BearingGuidance
from rgbd_v4.operable import OperablePolicy
from rgbd_v4 import motion_initialization as module


@pytest.fixture
def config(monkeypatch):
    import sys
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v11.json')


def guide(config):
    g=BearingGuidance(config,NativeAdapter(config),config['development']['stage2_navigation']['v3'])
    for seq in (1,2):
        g.views.append(dict(sequence=seq,time_s=seq*.1,category='board',epoch=0,
            pose=np.zeros(3),anchor=0,relative_yaw=0.,score=.9))
    return g,SimpleNamespace(source_pose=lambda a,p:p)


def test_observation_continues_after_old_source_radius_is_exhausted(config):
    g,slam=guide(config);pose=np.array([.57647,0.,0.])
    original=[v.copy() for v in g.views]
    selected=g.rank([],pose,1.,'board',0,slam)
    assert selected and selected[0][1][0]>.65
    assert all(np.linalg.norm(p-pose[:2])<=.6+1e-8 for _,p,_ in selected)
    assert all(v['time_s']==old['time_s'] for v,old in zip(g.views,original))
    g.current_origin_prefix=False
    assert not g.rank([],pose,1.,'board',0,slam)


@pytest.mark.parametrize('stamp,category,epoch',[(31.,'board',0),(1.,'sink',0),(1.,'board',1)])
def test_new_prefix_never_refreshes_expired_or_different_identity(config,stamp,category,epoch):
    g,slam=guide(config)
    assert not g.rank([],np.array([.57647,0,0]),stamp,category,epoch,slam)


def test_inconsistent_direction_cannot_authorize_longer_prefix(config):
    g,slam=guide(config);g.views[0]['relative_yaw']=math.pi
    assert not g.rank([],np.array([.57647,0,0]),1.,'board',0,slam)


def measured_stub(config,monkeypatch,fit_result=None):
    sample=np.tile([1.,0.,.8],(100,1));normal=np.tile([1.,0.,0.],(100,1))
    monkeypatch.setattr(module,'sparse_surface_samples',lambda *a:(sample,normal))
    calls=[]
    def fitter(a,b,n,initial=None):
        calls.append(initial.copy())
        return (np.eye(2),np.zeros(2),100,0.) if fit_result is None else fit_result
    monkeypatch.setattr(module,'fit_depth_se2_clouds',fitter)
    p=config['development']['stage2_navigation']['operable']
    fusion=SimpleNamespace(p=p,last=dict(reference_time_s=1.,observation_time_s=1.1),delta=lambda a,b:np.zeros(3))
    slam=SimpleNamespace(fusion=fusion,settings=config['development']['stage2_navigation']['slam'],camera={},extrinsic=np.eye(4))
    return slam,calls


def test_measured_initialization_still_needs_two_independent_densities(config,monkeypatch):
    slam,calls=measured_stub(config,monkeypatch)
    fit,d=module.measured_pair(slam,None,None,1.,1.1)
    assert fit is not None and d['consensus_strides']==[6,4]
    assert len(calls)==4 and not d['thresholds_relaxed']


def test_missing_sensor_interval_does_not_fabricate_seed(config,monkeypatch):
    slam,calls=measured_stub(config,monkeypatch);slam.fusion.delta=lambda a,b:None
    fit,d=module.measured_pair(slam,None,None,1.,1.1)
    assert fit is None and not calls and d['status']=='sensor_interval_unavailable'


def test_one_density_cannot_replace_cross_density_consensus(config,monkeypatch):
    slam,calls=measured_stub(config,monkeypatch)
    def samples(z,c,e,stride):return np.zeros((100,3)) if stride==2 else np.zeros((0,3)),np.zeros((100,3))
    monkeypatch.setattr(module,'sparse_surface_samples',samples)
    def fitter(a,b,n,initial=None):return (np.eye(2),np.zeros(2),100,0.) if len(a) else None
    monkeypatch.setattr(module,'fit_depth_se2_clouds',fitter)
    fit,d=module.measured_pair(slam,None,None,1.,1.1)
    assert fit is None and d['qualified_strides']==[2]


def test_seed_cannot_override_original_cycle_gate(config,monkeypatch):
    slam,calls=measured_stub(config,monkeypatch,fit_result=(np.eye(2),np.array([.01,0.]),100,0.))
    fit,d=module.measured_pair(slam,None,None,1.,1.1)
    assert fit is None and all(not a['accepted'] for a in d['attempts'])


def test_seed_cannot_override_original_depth_residual_gate(config,monkeypatch):
    slam,calls=measured_stub(config,monkeypatch,fit_result=(np.eye(2),np.zeros(2),100,.007))
    fit,d=module.measured_pair(slam,None,None,1.,1.1)
    assert fit is None and all(not a['accepted'] for a in d['attempts'])


def test_sensor_innovation_still_vetoes_consistent_geometry(config,monkeypatch):
    slam,calls=measured_stub(config,monkeypatch);slam.fusion.delta=lambda a,b:np.array([.10,0.,0.])
    fit,d=module.measured_pair(slam,None,None,1.,1.1)
    assert fit is None and all(not a['accepted'] for a in d['attempts'])


def test_original_rank_gate_rejects_one_wall_even_with_measured_seed():
    y,z=np.meshgrid(np.linspace(-1,1,20),np.linspace(.1,1,20))
    cloud=np.column_stack((np.ones(y.size),y.ravel(),z.ravel()))
    normals=np.tile([1.,0.,0.],(len(cloud),1))
    assert fit_depth_se2_clouds(cloud,cloud,normals,initial=[0.,0.,.01]) is None


@pytest.mark.parametrize('seed',[[0.,0.],[0.,0.,float('nan')]])
def test_nonfinite_or_malformed_initial_motion_is_rejected(seed):
    cloud=np.ones((100,3))
    with pytest.raises(ValueError):fit_depth_se2_clouds(cloud,cloud,cloud,initial=seed)


def test_translation_guard_stops_without_blacklisting_destination(config,monkeypatch):
    p=OperablePolicy(config,'board')
    try:
        p.stage=2;p.phase='transit';p.transit_path=np.array([[0,0],[.6,0.]])
        p.transit_role='bearing_observation';p.grid.time=1.;p.grid.current_pose=np.zeros(3)
        p.odometry.stationary_rotation=True
        p.odometry.translation_handover_ready=lambda f:False
        p.odometry.translation_handover_diagnostic=dict(ready=False,status='no_sensor_seeded_depth_consensus')
        circle=SimpleNamespace(clear=lambda q:True,blocked=np.zeros((10,10),bool),resolution=.05,shape=(10,10),cell=lambda q:np.array([5,5]))
        monkeypatch.setattr(p,'_refresh_circle',lambda:circle)
        monkeypatch.setattr(p,'_target_available',lambda t:False)
        monkeypatch.setattr('rgbd_v4.operable.margin',lambda *a:1.)
        monkeypatch.setattr(p,'_gate',lambda *a:pytest.fail('No motion lease may be requested'))
        out=p._travel(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True)
        assert not out.any() and p.status=='v4_observe_before_translation'
        assert not p.recovery.failed and p.recovery.pending is not None
        assert p.transit_path is not None
    finally:p.shutdown()


def test_translation_readiness_cannot_be_reused_by_a_new_camera_frame(config):
    p=OperablePolicy(config,'board')
    try:
        o=p.odometry;o.translation_handover_diagnostic=dict(status='current_full_se2_tracked',ready=True,observation_sequence=3)
        assert o.translation_handover_ready(SimpleNamespace(sequence=3))
        assert not o.translation_handover_ready(SimpleNamespace(sequence=4))
    finally:p.shutdown()
