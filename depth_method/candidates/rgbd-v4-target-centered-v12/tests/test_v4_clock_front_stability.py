"""Actual clock binding, front-edge outliers and independent map promotion."""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from rgbd_v4.clock_contract import sensor_time,assert_step,fit_sensor_clock,PHYSICS_DT
from rgbd_v4.clock_config import REVISION
import rgbd_v4.clock_config as clock_config
from rgbd_v4.edge_reference import EdgeReference
from rgbd_v4.operable import OperablePolicy
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeFrame

@pytest.fixture
def config(monkeypatch):
    import sys
    from femto_dev.synchronous_execution import REMOVED_MODULES
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(clock_config.__file__).parents[1]/'config/femto_depth_v4_target_centered_v5.json')

def test_raw_float_timestamp_quantizes_to_its_physics_tick():
    assert sensor_time(2.1000001430511475,2.,.1)==pytest.approx(.1)

def test_two_times_physics_clock_is_rejected():
    with pytest.raises(ValueError):sensor_time(2.2,2.,.1)

def test_half_tick_clock_shift_cannot_be_hidden():
    with pytest.raises(ValueError):sensor_time(2.+.1+PHYSICS_DT/2,2.,.11)

def test_stale_sensor_reading_is_not_restamped_as_current():
    with pytest.raises(ValueError):sensor_time(2.1,2.,.2)

def test_actual_step_must_match_registered_frequency():
    assert_step(2.,2.+PHYSICS_DT)
    with pytest.raises(RuntimeError):assert_step(2.,2.+1/60)

def test_clock_profile_retains_original_geometry_and_five_degree_arrival(config):
    p=OperablePolicy(config,'board')
    assert p.v4['revision']==REVISION
    assert p.op['physics_clock']=='verified_120_hz_with_raw_sensor_timestamps'
    assert p.op['arrival_yaw_rad']==pytest.approx(np.deg2rad(5))
    assert p.config['sensors']['imu'] and p.config['sensors']['wheel_odometry_for_localization']
    p.shutdown()

def test_one_direction_outlier_cannot_replace_the_committed_front(config):
    adapter=SimpleNamespace(project=lambda f:(None,np.ones((100,3)),None))
    slam=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.asarray(p))
    e=EdgeReference(config,adapter,slam)
    first=dict(point=np.array([1.,0.]),normal=np.array([-1.,0.]),tangent=np.array([0,1.]),yaw=0.,span_m=.8,residual_m=.001,points=100,height_m=.85)
    second=copy.deepcopy(first);second['yaw']=np.deg2rad(10)
    with patch('rgbd_v4.edge_reference.fit_front_edges',return_value=[first]):
        e.update(SimpleNamespace(sequence=1,time_s=1.),np.zeros(3),np.array([1.2,0,.85]))
    with patch('rgbd_v4.edge_reference.fit_front_edges',return_value=[second]):
        e.update(SimpleNamespace(sequence=2,time_s=1.3),np.zeros(3),np.array([1.2,0,.85]))
    assert e.current()['sequence']==1 and e.current()['yaw']==0.
    assert e.last['reason']=='direction_outlier_preserves_same_edge'

def test_only_independent_observations_promote_longterm_hits(config):
    p=OperablePolicy(config,'board');g=p.grid
    for i,t in enumerate([1.,1.1,1.21]):
        f=NativeFrame(np.zeros((720,1280,3),np.uint8),np.full((512,512),1.4,np.float32),t,t,t,i)
        aligned=p.adapter.aligned_depth_grid(f);g.integrate(aligned,np.zeros(3))
        assert np.isfinite(g.local_hit_at).any()
        if i<2:assert not np.isfinite(g.stable_hit_at).any()
    assert np.isfinite(g.stable_hit_at).any()
    p.shutdown()

def test_transfer_handover_does_not_skip_a_physics_tick():
    # A missed 30 Hz physics interval would leave the subsequent inertial
    # reading one complete control tick behind the next policy timestamp.
    with pytest.raises(ValueError):sensor_time(3.+1/30,2.,1.+2/30)
    assert sensor_time(3.+2/30,2.,1.+2/30)==pytest.approx(1.+2/30)

def test_static_clock_calibration_uses_measured_rates():
    raw=np.arange(12)*1/60+2.;physical=np.arange(12)*1/120+1.
    scale,residual=fit_sensor_clock(np.c_[raw,physical])
    assert scale==pytest.approx(.5) and residual<1e-8
    assert sensor_time(2.2,2.,.1,scale)==pytest.approx(.1)

def test_nonaffine_sensor_clock_cannot_be_calibrated_away():
    raw=np.arange(12)*1/60;physical=np.arange(12)*1/120;physical[6:]+=.02
    with pytest.raises(ValueError):fit_sensor_clock(np.c_[raw,physical])
