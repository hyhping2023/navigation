import sys
from pathlib import Path
import numpy as np
import pytest
from rgbdnav.contracts import transform
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_depth_track import BasinDepthTrack
from test_v4_target_centered import setup_track
from test_v4_basin_observation import bootstrap,send


@pytest.fixture
def inputs(monkeypatch):
 for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
 import rgbd_v4.basin_depth_policy as module
 cfg=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v36.json')
 old,f,mask=setup_track(cfg,np.tile([1.,0.,.8],(100,1)));t=BasinDepthTrack(cfg,'sink',old.adapter,old.odometry);bootstrap(t,f,mask)
 y,z=np.meshgrid(np.linspace(-.4,.4,81),np.linspace(.5,.8,31));points=np.column_stack((np.ones(y.size),y.ravel(),z.ravel()))
 source=dict(anchor=0,pose=np.zeros(3),points=points,sequence=15,time_s=1.5)
 t.whole_mask_surface=dict(points=points,sequence=15,time_s=1.5)
 assert t.install_front_reference(dict(normal=np.array([-1.,0.,0.]),point=np.array([1.,0.,.65])),source)
 f.sequence=40;f.time_s=f.depth_time_s=4.;return t,f,mask


def set_points(t,points):
 cloud=transform(np.asarray(points).reshape(-1,3),np.linalg.inv(t.extrinsic))
 t.adapter.project=lambda f:(None,cloud,None,None,None,None,None)


def test_current_depth_continues_identity_without_semantic_or_geometry_restamp(inputs):
 t,f,m=inputs;stamp=t.front_reference['time_s'];r=t.live_with_depth(f,np.zeros(3))
 assert r['valid'] and r['identity_source_sequence']==40 and r['identity_age_s']==0
 assert r['identity_source_kind']=='current_registered_depth_on_original_basin_surface'
 assert r['semantic_identity']['source_sequence']==15 and r['semantic_identity']['age_s']==2.5
 assert r['source_sequence']==15 and r['source_time_s']==stamp and t.identity_sequence==15
 assert not r['current_depth_continuity']['semantic_timestamp_restamped']


def test_current_background_cannot_confirm_old_basin(inputs):
 t,f,m=inputs;set_points(t,np.tile([2.,0.,.8],(100,1)));r=t.live_with_depth(f,np.zeros(3))
 assert not r['valid'] and r['current_depth_continuity']['matched_depth_points']==0


def test_no_metric_surface_does_not_create_depth_identity(inputs):
 t,f,m=inputs;set_points(t,np.empty((0,3)))
 assert not t.live_with_depth(f,np.zeros(3))['valid']


def test_old_depth_stamp_cannot_be_claimed_as_current_identity(inputs):
 t,f,m=inputs;f.depth_time_s=3.
 assert not t.live_with_depth(f,np.zeros(3))['valid']


def test_depth_does_not_renew_expired_geometry_memory(inputs):
 t,f,m=inputs;f.time_s=f.depth_time_s=242.;f.sequence=2420
 assert not t.live_with_depth(f,np.zeros(3))['valid'] and t.front_reference['time_s']==1.5


def test_two_actual_depth_frames_have_distinct_source_ids_and_same_geometry(inputs):
 t,f,m=inputs;a=t.live_with_depth(f,np.zeros(3));f.time_s=f.depth_time_s=4.6;f.sequence=46;b=t.live_with_depth(f,np.zeros(3))
 assert a['identity_source_sequence']==40 and b['identity_source_sequence']==46
 assert a['source_sequence']==b['source_sequence']==15 and t.front_reference['time_s']==1.5


def test_graph_correction_applies_to_actual_surface_samples(inputs):
 t,f,m=inputs;t.odometry.source_pose=lambda *a:np.array([.2,0.,0.])
 assert t.live_with_depth(f,np.array([.2,0.,0.]))['valid']
 assert not t.live_with_depth(f,np.zeros(3))['valid']


def test_current_semantic_evidence_keeps_original_kind_and_source(inputs):
 t,f,m=inputs;f.sequence=20;f.time_s=f.depth_time_s=2.;t.view_refresh_allowed_since_s=None
 send(t,f,m,20,2.);r=t.live_with_depth(f,np.zeros(3))
 assert r['valid'] and r['identity_source_kind']=='actual_current_same_instance_semantic_RGBD'
 assert r['identity_source_sequence']==20 and r['source_sequence']==15
