"""Work-area approach, evidence clearing and independent sensor regressions."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeFrame
from rgbd_v4.operable_config import SETTINGS,REVISION
import rgbd_v4.operable_config as operable_config
from rgbd_v4.operable import OperablePolicy
from rgbd_v4.edge_reference import fit_front_edges,EdgeReference
from rgbd_v4.task_region import RegionTrack,workarea_mask
from rgbd_v4.recovery import Recovery
from rgbd_v4.fusion import MotionBuffer,validate_samples,FusedPivotSLAM
from rgbd_v4.dual_map import DualRayMap
from test_v4_target_centered import setup_track

@pytest.fixture
def configured(monkeypatch):
    import sys
    from femto_dev.synchronous_execution import REMOVED_MODULES
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(operable_config.__file__).parents[1]/'config/femto_depth_v4_target_centered_v4.json')

@pytest.fixture
def policy(configured):
    p=OperablePolicy(configured,'board');yield p;p.shutdown()

def vertical_edge(x=1.):
    y,z=np.meshgrid(np.linspace(-.4,.4,70),np.linspace(.65,.85,20))
    return np.column_stack((np.full(y.size,x),y.ravel(),z.ravel()))

def test_new_runtime_keeps_region_and_one_arrival_contract(policy):
    assert policy.v4['arrival_protocol']=='workarea_front_aligned_v1'
    assert policy.v4['revision']==REVISION
    assert isinstance(policy.target,RegionTrack) and isinstance(policy.grid,DualRayMap)
    assert not any(hasattr(policy,n) for n in ['frontal','approach_reference','practical_dock'])

def test_single_body_height_and_margin_are_retained(policy):
    assert np.allclose(policy.grid.band,[.04132135957479477,1.035])
    assert policy.config['robot']['obstacle_margin_m']==.04
    assert policy.radius==pytest.approx(.43777456082417926)

def test_front_edge_orientation_uses_many_measured_points():
    results=fit_front_edges(vertical_edge(),[1.2,0,.87],[0,0],SETTINGS)
    assert results and abs(results[0]['yaw'])<.02 and results[0]['span_m']>.6
    assert results[0]['normal'][0]<-.99

def test_floor_and_unrelated_workarea_do_not_choose_heading():
    rng=np.random.default_rng(2);floor=rng.uniform([-1,-1,0],[2,1,.02],(2000,3))
    assert not fit_front_edges(floor,[1.2,0,.87],[0,0],SETTINGS)
    assert not fit_front_edges(vertical_edge(3.),[1.2,0,.87],[0,0],SETTINGS)

def test_rear_surface_cannot_be_front_of_target():
    assert not fit_front_edges(vertical_edge(1.6),[1.,0,.87],[0,0],SETTINGS)

def test_edge_side_does_not_flip_at_a_corner():
    results=fit_front_edges(vertical_edge(),[1.2,0,.87],[0,0],SETTINGS,previous_normal=np.array([0.,-1.]))
    assert not results

def test_sparse_two_point_edge_is_rejected():
    assert not fit_front_edges(np.array([[1,-.4,.85],[1,.4,.85]]),[1.2,0,.87],[0,0],SETTINGS)

def test_first_region_does_not_follow_every_semantic_center(configured):
    t,f,m=setup_track(configured,np.tile([1.,0.,.8],(100,1)))
    r=RegionTrack(configured,'board',t.adapter,t.odometry)
    assert r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    first=r.center().copy();f.sequence=2;f.time_s=1.5
    assert r.update_native(f,np.array([.1,0,0]),[dict(mask=m,score=.99)])
    assert np.linalg.norm(r.center()-first)<.025
    assert r.region['sequence']==1 and r.region['time_s']==1.

def test_region_reanchors_without_freshening_observation(configured):
    t,f,m=setup_track(configured,np.tile([1.,0.,.8],(100,1)));r=RegionTrack(configured,'board',t.adapter,t.odometry)
    r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)]);before=r.center().copy()
    r.odometry.source_pose=lambda a,p:np.asarray(p)+[.2,0,0]
    r.reanchor();assert r.center()[0]==pytest.approx(before[0]+.2)
    assert r.region['time_s']==1. and r.fix['time_s']==1.

def test_different_instance_does_not_relock_region(configured):
    t,f,m=setup_track(configured,np.tile([1.,0.,.8],(100,1)));r=RegionTrack(configured,'board',t.adapter,t.odometry)
    r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)]);old=r.center().copy();f.sequence=2;f.time_s=2.
    assert not r.update_native(f,np.array([2.,0,0]),[dict(mask=m,score=.99)])
    assert np.allclose(old,r.center())

def test_recovery_remembers_failed_destination():
    r=Recovery(SETTINGS);r.reject('unknown',1.,np.zeros(3),[1.,0],{'cell':[3,4]})
    assert r.blocked([1.1,0],2.) and not r.blocked([2.,0],2.)
    assert not r.blocked([1.,0],14.)

def test_recovery_is_bounded_and_changes_view():
    r=Recovery(SETTINGS)
    for i in range(3):
        r.reject('unknown',i*2.,np.zeros(3),[1.,0],{})
        assert r.begin(np.zeros(3),i*2.+.1,.5) is None
        assert r.begin(np.zeros(3),i*2.+1.,.5)==pytest.approx(.22)
    r.reject('unknown',7.,np.zeros(3),[1,0],{})
    assert r.begin(np.zeros(3),8.,.5)=='exhausted'

def test_rejection_exports_geometry_and_source_reason(policy):
    policy.grid.time=1.;policy.grid.current_pose=np.zeros(3);policy.transit_path=np.array([[0,0],[1,0]])
    policy.transit_clearance_diagnostic={'reason':'current_physical_circle_blocked','margin_m':-.01}
    policy._transit_stop_replan('v4_current_motion_rejected')
    assert policy.recovery.last['diagnostic']['margin_m']==-.01
    assert policy.recovery.blocked([1,0],1.)

def sample(t,left=0.,right=0.,gyro=0.):
    return dict(time_s=t,gyro_rad_s=[0,0,gyro],accel_m_s2=[0,0,9.81],
        wheel_positions_rad=[left,right],valid=True,source='imu_sensor_and_joint_encoders')

def test_encoder_gyro_interval_recovers_measured_translation():
    b=MotionBuffer(SETTINGS);r=SETTINGS['wheel_radius_m']
    rows=[sample(i*.01,i*.001/r,i*.001/r) for i in range(11)]
    b.add(rows,.1);assert np.allclose(b.delta(0.,.1),[.01,0,0])
    assert b.last['command_integrated'] is False

def test_gyro_turn_matches_encoder_arc():
    b=MotionBuffer(SETTINGS);r=SETTINGS['wheel_radius_m'];track=SETTINGS['wheel_track_m']
    rows=[sample(i*.01,-i*.01*track/(2*r),i*.01*track/(2*r),1.) for i in range(11)]
    b.add(rows,.1);assert np.allclose(b.delta(0.,.1),[0,0,.1])

@pytest.mark.parametrize('kind',['world_pose','orientation','commands','stale','future','reordered','nan','wrong_source'])
def test_sensor_boundary_rejects_privileged_or_invalid_data(kind):
    rows=[sample(0.),sample(.1)]
    if kind in ('world_pose','orientation','commands'):rows[-1][kind]=[0,0,0]
    elif kind=='stale':rows=[sample(0.)]
    elif kind=='future':rows[-1]['time_s']=.3
    elif kind=='reordered':rows.reverse()
    elif kind=='nan':rows[-1]['gyro_rad_s'][2]=float('nan')
    else:rows[-1]['source']='command_vw'
    with pytest.raises(ValueError):validate_samples(rows,.2,SETTINGS)

def test_long_sensor_gap_cannot_integrate_prediction():
    b=MotionBuffer(SETTINGS);b.add([sample(0.),sample(.3)],.3)
    assert b.delta(0.,.3) is None

def test_duplicate_samples_do_not_double_integrate():
    b=MotionBuffer(SETTINGS);rows=[sample(0.),sample(.1)]
    b.add(rows,.1);b.add(rows,.1);assert len(b.rows)==2

def test_new_native_input_explicitly_accepts_only_raw_sensor_payload(configured):
    frame=NativeFrame(np.zeros((720,1280,3),np.uint8),np.full((512,512),np.nan,np.float32),0.,0.,0.,0,(sample(0.),))
    assert frame.validate(configured) is frame

def test_new_raw_sensor_payload_is_rejected_by_old_contract(configured):
    c=copy.deepcopy(configured);c['development']['stage2_navigation'].pop('operable')
    frame=NativeFrame(np.zeros((720,1280,3),np.uint8),np.full((512,512),np.nan,np.float32),0.,0.,0.,0,(sample(0.),))
    with pytest.raises(ValueError):frame.validate(c)

def test_map_decay_never_authorizes_unknown(policy):
    g=policy.grid;g.time=300.;g.free_at.fill(-np.inf);g.occupied.fill(False)
    assert not g.free_voxels().any()

def test_expired_obstacle_confidence_still_withholds_free(policy):
    g=policy.grid;g.time=300.;g.free_at.fill(299.);g.occupied.fill(False)
    g._expired_uncertain=np.zeros_like(g.occupied);g._expired_uncertain[2,3,0]=True
    assert not g.free_voxels()[2,3,0]
    assert not g.qualify_coarse([[2,3,0]])[0]

def test_local_export_does_not_clear_unseen_longterm_obstacle(policy):
    g=policy.grid;g.time=10.;g.hit_at[2,3,0]=9.;g.raw_occupied[2,3,0]=True;g.occupied[2,3,0]=True
    assert not g.export_temporal()['v4_local_free'][2,3]
    assert g.export_temporal()['v4_longterm_occupied'][2,3]

def test_map_clearing_needs_multiple_independent_sources(policy):
    g=policy.grid;assert g.op['clearing_observations']==4 and g.op['clearing_interval_s']==.2
    assert g.op['clearing_depth_margin_m']>g.resolution

def test_dirty_tiles_cannot_authorize_motion(policy):
    g=policy.grid;g.time=1.;g.free_at.fill(1.);g.dirty_mask[2,3,0]=True
    assert not g.free_voxels()[2,3,0]

def test_sensor_fusion_does_not_accept_large_visual_jump(policy):
    s=policy.odometry;s.native_reference=(None,None,0.,None)
    s.fusion.add([sample(0.),sample(.1)],.1)
    fit=(np.eye(2),np.array([-.07,0]),100,.001)
    with patch('rgbd_v4.fusion.VisualSLAM.validate_native_motion',return_value=(fit,'native_fit')):
        result,reason=s.validate_native_motion(SimpleNamespace(time_s=.1),fit,'native_fit',.1)
    assert result is None and reason=='v4_visual_inertial_innovation_rejected'

def test_missing_sensors_keep_original_visual_acceptance(policy):
    s=policy.odometry;s.native_reference=(None,None,0.,None);fit=(np.eye(2),np.zeros(2),100,.001)
    with patch('rgbd_v4.fusion.VisualSLAM.validate_native_motion',return_value=(fit,'native_fit')):
        accepted,reason=s.validate_native_motion(SimpleNamespace(time_s=.1),fit,'native_fit',.1)
    assert accepted is fit and reason=='native_fit' and not s.fusion_diagnostic['available']

def prepare_old_hit(g):
    point=np.array([1.,0.,.70]);ij=g.cells(point[:2]);q=(*ij,0)
    g.hit_at[q]=0.;g.ever_hit_at[q]=0.;g.raw_occupied[q]=True;g.occupied[q]=True;g.hit_z[tuple(ij)]=point[2]
    bin_id=int((point[2]-g.band[0])/.05)
    g.hit_height_mask[tuple(ij)]=np.uint32(1)<<np.uint32(bin_id)
    return ij,q,bin_id

def test_old_hit_clears_only_after_independent_through_observations(policy):
    g=policy.grid;ij,q,bin_id=prepare_old_hit(g)
    frame=SimpleNamespace(depth_m=np.full((512,512),2.5,np.float32))
    for t in [1.,1.21,1.42]:
        g.time=t;g._clear_candidates(frame,np.zeros(3));assert not np.isfinite(g.cleared_at[q])
    g.time=1.63;g._clear_candidates(frame,np.zeros(3))
    assert g.cleared_at[q]==pytest.approx(1.63)

@pytest.mark.parametrize('kind',['occlusion','invalid_depth','same_exposure','another_height'])
def test_missing_or_unrelated_rays_cannot_erase_old_hit(policy,kind):
    g=policy.grid;ij,q,bin_id=prepare_old_hit(g)
    depth=np.full((512,512),2.5,np.float32)
    if kind=='occlusion':depth.fill(.4)
    elif kind=='invalid_depth':depth.fill(np.nan)
    elif kind=='another_height':
        # Valid lower-half rays do not prove an upper-half obstacle footprint.
        depth[:256]=np.nan
    for t in [1.,1.21,1.42,1.63]:
        g.time=1. if kind=='same_exposure' else t
        g._clear_candidates(SimpleNamespace(depth_m=depth),np.zeros(3))
    assert not np.isfinite(g.cleared_at[q])

def test_two_heights_in_one_cell_need_both_to_be_cleared(policy):
    g=policy.grid;ij,q,low=prepare_old_hit(g);high=min(g.height_bins-1,low+5)
    g.hit_height_mask[tuple(ij)]|=np.uint32(1)<<np.uint32(high)
    depth=np.full((512,512),2.5,np.float32);depth[:256]=np.nan
    for t in [1.,1.21,1.42,1.63]:
        g.time=t;g._clear_candidates(SimpleNamespace(depth_m=depth),np.zeros(3))
    assert not np.isfinite(g.cleared_at[q])

def test_front_alignment_is_part_of_confirmation(policy):
    policy.phase='entry_turn';policy.stage=3;policy.native_frame=SimpleNamespace(sequence=10)
    policy.target.region={'present':True};policy.target.fix=dict(sequence=1,time_s=1.)
    policy.target.live=lambda p,t:dict(valid=True,center_error=0.,source_age_s=.1,point_base=[.5,0,.8])
    policy.edge_diagnostic=dict(valid=True,yaw_error_rad=math.radians(7))
    frame=SimpleNamespace(time_s=1.,sequence=10)
    with patch('rgbd_v4.operable.measured_gap',return_value=dict(valid=True,associated_with_target=True,front_gap_m=.2)):
        policy._waiting_for_pivot_reference=lambda c:False;policy._gate=lambda p,c:True
        command=policy._align(frame,np.zeros(3),True)
    assert command[0]==0 and command[1]>0 and not policy.arrival_result['eligible']

def test_board_handle_does_not_move_working_face_center():
    mask=np.zeros((100,200),bool);mask[25:75,80:160]=True;mask[45:55,20:80]=True
    focused=workarea_mask(mask,'board');x=np.nonzero(focused)[1]
    assert x.min()==80 and x.max()==159
    assert np.array_equal(workarea_mask(mask,'sink'),mask)

def test_joint_encoder_wrap_is_not_a_full_turn_translation():
    b=MotionBuffer(SETTINGS)
    b.add([sample(0.,3.13,3.13),sample(.1,-3.13,-3.13)],.1)
    assert b.delta(0.,.1)[0]==pytest.approx((2*math.pi-6.26)*SETTINGS['wheel_radius_m'])

def test_stopped_depth_recovery_cannot_bypass_inertial_innovation(policy):
    s=policy.odometry;s.native_reference=(None,None,0.,None);s.native_frame=SimpleNamespace(time_s=.1)
    s.fusion.add([sample(0.),sample(.1)],.1)
    jump=(np.eye(2),np.array([-.07,0]),100,.001)
    with patch('rgbd_v4.fusion.VisualSLAM.depth_motion_fit',return_value=jump):
        assert s.depth_motion_fit(np.ones((10,10))) is None
    assert s.fusion_diagnostic['reason']=='depth_recovery_contradicts_measured_inertial_interval'

def test_idle_semantic_worker_is_woken_and_rejects_late_work():
    from rgbd_v2.semantic_async import AsyncSemantics
    worker=AsyncSemantics(SimpleNamespace(detect=lambda f,c:[]))
    assert worker.close()
    assert not worker.submit(object())

def test_active_semantics_shutdown_stays_bounded_and_preserves_source():
    import threading
    from rgbd_v2.semantic_async import AsyncSemantics,SemanticSource
    began=threading.Event();release=threading.Event()
    def detect(f,c):began.set();release.wait(2);return []
    worker=AsyncSemantics(SimpleNamespace(detect=detect));source=SemanticSource(None,0,(0,0,0),'board','a')
    worker.submit(source);assert began.wait(1)
    assert not worker.close(.001)
    release.set();assert worker.close(1)
    assert worker.poll()[0]['source'] is source
