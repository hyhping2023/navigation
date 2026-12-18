from types import SimpleNamespace
import numpy as np
from femto_dev.full36 import load_full36,Full36Policy
from femto_dev.aligned_close import load_aligned_close
from evaluation.full36 import score_surface,task_score


def test_all_stations_close_without_changing_previous_profile_or_prior():
    old=load_aligned_close();new=load_full36()
    assert all(v==.12 for v in new['development']['station_standoff_from_measured_surface_m'].values())
    assert old['development']['station_standoff_from_measured_surface_m']['sink']==.50
    assert old['development']['three_stage']==new['development']['three_stage']


def test_continuous_switch_keeps_original_anchor_map_pose_and_timestamps():
    p=Full36Policy(load_full36(),'board');p.terminal=True;p.status='arrived_rgbd_confirmed'
    anchor=np.array([.1,.2,.3]);p.checker.anchor=anchor.copy();p.start_prior_anchor=anchor.copy()
    p.odometry.pose=np.array([.8,.2,.1]);grid=p.grid;time=p.grid.time;epoch=p.epoch
    reference=object();native_reference=object();p.odometry.reference=reference;p.odometry.native_reference=native_reference
    p.set_goal('sink')
    assert p.stage==2 and p.epoch!=epoch and p.leg==1 and not p.terminal
    assert p.grid is grid and p.grid.time==time
    assert np.array_equal(p.checker.anchor,anchor) and np.array_equal(p.start_prior_anchor,anchor)
    assert np.array_equal(p.odometry.pose,[.8,.2,.1])
    assert p.odometry.reference is reference and p.odometry.native_reference is native_reference


def test_surface_scoring_handles_north_and_east_station_fronts():
    boxes=load_full36()['robot']['collision_boxes_base']
    for q,d in [([.6025,0,0],dict(category='board',normal=[-1,0],surface_xy=[1,0])),
                ([0,.6025,np.pi/2],dict(category='fridge',normal=[0,-1],surface_xy=[0,1]))]:
        s=score_surface(q,d,boxes,'arrived_rgbd_confirmed',[])
        assert s['strict_success'] and abs(s['GT_nearest_body_front_gap_m']-.12)<1e-7


def test_failed_or_missing_source_cannot_be_full_transfer_success():
    final=dict(strict_success=True,practical_success=True)
    assert not task_score(final,[],True)['strict_success']
    assert not task_score(final,[dict(evaluation=dict(strict_success=False,practical_success=False))],True)['strict_success']
    assert task_score(final,[],False)['strict_success']


def test_saved_target_marker_is_the_estimate_and_is_absent_before_observation(tmp_path):
    from femto_dev.inference import save_map_snapshot
    p=Full36Policy(load_full36(),'board');p.grid.time=0.
    save_map_snapshot(p,tmp_path/'empty.npz',0)
    with np.load(tmp_path/'empty.npz')as f:assert f['target_center'].size==0
    center=np.array([1.1,.2,.85]);p.target.fix=dict(center=center,surface=np.array([.8,.2,.82]),normal=np.array([-1.,0]),time_s=0.,sequence=0)
    save_map_snapshot(p,tmp_path/'observed.npz',1)
    with np.load(tmp_path/'observed.npz')as f:
        assert np.array_equal(f['target_center'],center)
        assert not f['target_confirmed'] and f['target_category'].item()=='board'
