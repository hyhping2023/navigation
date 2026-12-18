from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np
import pytest

from femto_dev.navigation import (FemtoPolicy,FemtoReceiver,NativeAdapter,NativeFrame,
    Panorama,RotationReservationChecker,load_development,utility,fit_stationary_yaw,fit_stationary_depth_yaw)
from rgbdnav.contracts import base_from_optical,pose_matrix
import femto_dev.navigation as navigation_module
from femto_dev.dataset import disk_clearance,generate
from rgbdnav.visibility_map import VisibilityMap,DepthSweep
from rgbnav.motion_lease import leased_motion_safe


@pytest.fixture
def c():return load_development()


@pytest.mark.parametrize('field,value',[('initial_full_rotation_clearance_guaranteed_by_protocol',False),('write_reservation_into_free_map',True),('linear_motion_allowed',True)])
def test_clear_spin_contract_is_enforced(tmp_path,monkeypatch,field,value):
    path=Path(__file__).parents[1]/'config/femto_development_v1.json'
    d=json.loads(path.read_text());d['startup'][field]=value
    (tmp_path/'config').mkdir();(tmp_path/'config/femto_development_v1.json').write_text(json.dumps(d))
    monkeypatch.setattr(navigation_module,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='rotation-only prior'):load_development()


@pytest.mark.parametrize('speed,limit',[(.8,.4),(1.3,1.3),(-.1,.8)])
def test_fast_spin_rejects_unexecutable_or_unobservable_speed(tmp_path,speed,limit):
    path=Path(__file__).parents[1]/'config/femto_development_v1.json'
    d=json.loads(path.read_text());d['startup']['angular_speed_rad_s']=speed
    d['execution_angular_limit_rad_s']=limit
    candidate=tmp_path/'speed.json';candidate.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='tracking limits'):load_development(candidate)


def test_fast_spin_limit_reaches_receiver_without_changing_braking():
    path=Path(__file__).parents[1]/'config/femto_fast_mapping_v1.json'
    fast=load_development(path);normal=load_development()
    assert fast['execution']['angular_speed_rad_s']==.8
    assert fast['execution']['max_command_delta_per_control']==normal['execution']['max_command_delta_per_control']
    assert FemtoPolicy(fast,'fridge').planner.config['execution']['angular_speed_rad_s']==.4
    r=FemtoReceiver(fast,'fast')
    p=dict(method_revision='rgbd-femto-dev-v1',epoch='fast',observation_time_s=0.,valid_for_s=.2,command_vw=[0,.8],stage=1,lidar_used=False,oracle_used=False)
    assert r.offer(p,0.)
    p['command_vw']=[0,1.];assert not r.offer(p,0.)


def native(c,t=0.,sequence=0):
    d=c['development'];r=d['rgb'];z=d['depth']
    return NativeFrame(np.full((r['height'],r['width'],3),150,np.uint8),np.full((z['height'],z['width']),2.,np.float32),t,t,t,sequence)


@pytest.mark.parametrize('field',['world_pose','map','lidar','goal_xy','spawn_clearance','rotation_certified'])
def test_native_boundary_rejects_setup_data(c,field):
    f=native(c);p=dict(rgb=f.rgb,depth_m=f.depth_m,time_s=0.,rgb_time_s=0.,depth_time_s=0.,sequence=0);p[field]=True
    with pytest.raises(ValueError,match='privileged'):NativeFrame.from_arrays(p,c)


def test_dual_stream_retains_depth_outside_rgb(c):
    a=NativeAdapter(c);f=a.aligned_depth_grid(native(c))
    valid=np.isfinite(f.depth_m);rgb_valid=a.color_mask>0
    assert f.depth_m.shape==(512,512) and f.rgb.shape==(512,512,3)
    assert valid.sum()>2*rgb_valid.sum()>0
    assert np.all(f.depth_m[valid]==2.)
    assert not np.isfinite(f.depth_m[0,0])
    assert np.all(f.rgb[~rgb_valid]==0) or np.count_nonzero(f.rgb[~rgb_valid])<10000


def test_dual_stream_sync_rejection(c):
    f=native(c)
    with pytest.raises(ValueError,match='unsynchronized'):
        NativeFrame(f.rgb,f.depth_m,0.,.1,0.,0).validate(c)


def test_self_range_filter_does_not_clear_space_or_remove_nearer_object(c):
    a=NativeAdapter(c);f=native(c);mask=np.isfinite(a.self_depth)
    f.depth_m[mask]=a.self_depth[mask]
    projected=a.aligned_depth_grid(f)
    assert np.isnan(projected.depth_m[mask]).all()
    f.depth_m[mask]=a.self_depth[mask]-.08
    projected=a.aligned_depth_grid(f)
    assert np.isfinite(projected.depth_m[mask]).all()


def test_featureless_input_cannot_spin_and_start_timeout_still_applies(c):
    p=FemtoPolicy(c,'fridge')
    first=p.step_native(native(c))
    assert first['command_vw']==[0.,0.] and not first['tracking']['tracked']
    later=p.step_native(native(c,30.,1))
    assert later['terminal'] and later['status']=='panorama_timeout' and later['command_vw']==[0.,0.]


def test_panorama_is_stationary_segmented_measured_rotation(c):
    p=Panorama(c['development']['startup']);yaw=0.;command=np.zeros(2)
    done=False
    for i in range(301):
        yaw+=command[1]*.1
        command,done,status=p.step(np.array([2.,1.,math.atan2(math.sin(yaw),math.cos(yaw))]),i*.1,abs(command[1])<1e-9,1.)
        assert command[0]==0 and command[1]>=0
        if done:break
    assert done and p.views==9 and p.progress>=2*math.pi-.025
    assert i*.1<30 and status=='panorama_complete'


def test_commanding_rotation_does_not_count_as_observation(c):
    p=Panorama(c['development']['startup'])
    for i in range(301):command,done,status=p.step(np.zeros(3),i*.1,True,1.)
    assert not done and p.progress==0 and p.failure=='panorama_timeout'


def test_panorama_drift_aborts_without_egress(c):
    p=Panorama(c['development']['startup']);p.step(np.array([4.,3.,0.]),0.,True,1.)
    command,done,status=p.step(np.array([4.03,3.,.1]),.1,False,1.)
    assert not command.any() and not done and status=='panorama_center_drift'


def test_rotation_prior_is_scoped_and_never_populates_map(c):
    cc=deepcopy(c);cc['mapping']['extent_m']=3.
    grid=VisibilityMap(cc);strict=DepthSweep(grid)
    prior=RotationReservationChecker(strict,np.zeros(3),cc['development']['startup'])
    assert not leased_motion_safe(strict,np.zeros(3),[0,0],[0,.35])
    assert leased_motion_safe(prior,np.zeros(3),[0,0],[0,.35])
    assert not np.isfinite(grid.free_at).any()
    assert not leased_motion_safe(prior,np.zeros(3),[0,0],[.01,0])
    assert not prior.batch_poses([[.03,0,0]])[0]


def test_measured_obstacle_vetoes_start_prior(c):
    cc=deepcopy(c);cc['mapping']['extent_m']=3.
    grid=VisibilityMap(cc);xy=grid.cells([.35,0]);grid.occupied[xy[0],xy[1],10]=True
    prior=RotationReservationChecker(DepthSweep(grid),np.zeros(3),cc['development']['startup'])
    assert not leased_motion_safe(prior,np.zeros(3),[0,0],[0,.35])


def test_goal_switch_preserves_session_but_not_prior_anchor(c):
    p=FemtoPolicy(c,'fridge');tracker=p.odometry;grid=p.grid
    p.odometry.pose=np.array([3.,2.,.4]);grid.time=12.;grid.free_at[0,0,0]=3.
    p.terminal=True;p.status='arrived_rgbd_confirmed';epoch=p.epoch
    p.set_goal('board')
    assert p.odometry is tracker and p.grid is grid
    assert np.allclose(p.odometry.pose,[3.,2.,.4]) and p.grid.free_at[0,0,0]==3.
    assert p.stage==1 and not p.terminal and p.epoch!=epoch and p.panorama.anchor is None
    p.panorama.step(p.odometry.pose,12.1,True,0.)
    assert np.allclose(p.panorama.anchor,[3.,2.,.4])


def test_femto_receiver_expiry_and_no_startup_translation(c):
    r=FemtoReceiver(c,'epoch')
    packet=dict(method_revision='rgbd-femto-dev-v1',epoch='epoch',observation_time_s=0.,valid_for_s=.2,command_vw=[0,.35],stage=1,lidar_used=False,oracle_used=False)
    assert r.offer(packet,0.)
    for i in range(22):r.tick(i/30,0.,0.)
    assert np.allclose(r.applied,[0,0])
    packet.update(observation_time_s=1.,command_vw=[.01,0])
    assert not r.offer(packet,1.)


def test_priority_gate_precedes_high_reward(c):
    p=json.loads((Path(__file__).parents[1]/'designs/femto_three_stage_migration_v1.json').read_text())['priority_design']
    profile=p['profiles']['continuous_station_transfer']
    assert utility({k:1 for k in profile},{},profile,p['common_normalized_penalties'],False)==-math.inf


def test_stationary_yaw_is_measured_with_outliers_not_integrated_commands():
    rng=np.random.default_rng(123);old=rng.uniform([.4,-1.,.05],[2.5,1.,1.2],(100,3));theta=.035
    new=old.copy();cs,sn=math.cos(theta),math.sin(theta)
    new[:,:2]=old[:,:2]@np.array([[cs,-sn],[sn,cs]])
    new+=rng.normal(0,.002,new.shape);new[:20]=rng.uniform(-3,3,(20,3))
    result=fit_stationary_yaw(old,new)
    assert result is not None and result[0]==pytest.approx(theta,abs=.001)
    assert result[1].sum()>=75
    shifted=old+np.array([.2,0,0])
    assert fit_stationary_yaw(old,shifted) is None


def test_depth_yaw_recovers_vertical_plane_rotation_and_rejects_floor(c):
    camera=c['camera'];ext=base_from_optical(camera);v,u=np.mgrid[:512,:512];k=np.asarray(camera['K'])
    rays=np.stack(((u+.5-k[0,2])/k[0,0],(v+.5-k[1,2])/k[1,1],np.ones(u.shape)),axis=-1)
    def plane(theta,axis,value):
        t=pose_matrix([0,0,theta])@ext;directions=rays@t[:3,:3].T
        z=(value-t[axis,3])/directions[:,:,axis]
        z[(z<.25)|(z>2.88)]=np.nan
        return z.astype(np.float32)
    fit=fit_stationary_depth_yaw(plane(0,0,1.8),plane(.035,0,1.8),camera,ext)
    assert fit is not None and fit[0]==pytest.approx(.035,abs=.001)
    assert fit_stationary_depth_yaw(plane(0,2,0),plane(.035,2,0),camera,ext) is None


def test_new_dataset_retains_all_groups_and_qualifies_rotation():
    path=Path(__file__).parents[2]/'classroom_scene/config/rgbd_cases_v4.json'
    source=json.loads(path.read_text());d=generate(source)
    assert len(d['cases'])==36
    for group,n in d['groups'].items():assert sum(c['group']==group for c in d['cases'])==n
    assert min(c['spawn_disk_clearance_m'] for c in d['cases'])>=.51
    warm=[c for c in d['cases'] if c['group']=='station_transfer_continuous_session']
    assert len({(c['source_station'],c['target']) for c in warm})==6
    for c in warm:
        assert c['no_teleport_after_warmup']
        assert disk_clearance(c['source_arrival_zone_xy'],source['geometry']['rectangles'])>=.59
