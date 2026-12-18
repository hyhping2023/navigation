"""Target directions without depth and translation-to-pivot handover."""
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rgbd_v3 import configuration
from rgbd_v3.policy import CircularNavigationPolicy
from rgbd_v2.semantic_async import SemanticSource
from femto_dev.stage2_nav3d import load_nav3d


@pytest.fixture
def policy(monkeypatch):
    import sys
    from femto_dev.synchronous_execution import REMOVED_MODULES
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    c=load_nav3d(Path(configuration.__file__).parents[1]/'config/femto_depth_v3_circular_navigation_v21.json')
    p=CircularNavigationPolicy(c,'board');p.grid.time=2.;p.grid.free_at.fill(2.)
    p.grid.occupied.fill(False);p.grid.revision+=1;p.grid.current_pose=np.zeros(3)
    p.stage=2;p.phase='transit';p.odometry.source_pose=lambda a,q:np.asarray(q)
    p.odometry.navigation_pivot_diagnostic=dict(enabled=True)
    return p


def hints(p,now=1.,yaw=0.,epoch=None,category='board'):
    for index in range(2):
        p.bearing_guide.views.append(dict(sequence=index,time_s=now-.1+index*.1,
            anchor=0,pose=np.zeros(3),relative_yaw=yaw,score=.9,
            category=category,epoch=p.epoch if epoch is None else epoch))


def test_same_category_bearings_beat_opposite_semantic_exploration_without_metric_target(policy):
    hints(policy)
    policy.transit_role='exploration';policy.transit_path=np.array([[0,0],[-1,0]])
    command=policy._travel(SimpleNamespace(time_s=2.),np.zeros(3),True)
    assert policy.transit_role=='bearing_observation'
    assert policy.transit_path[-1,0]>.15 and command[0]>0
    assert command[0]<=.12 and policy.target.fix is None and policy.dock_plan is None


@pytest.mark.parametrize('category,epoch,stamp',[('sink',None,2.),('board','old-task',2.),('board',None,40.)])
def test_wrong_category_epoch_or_stale_bearing_has_no_guidance(policy,category,epoch,stamp):
    hints(policy,category=category,epoch=epoch)
    assert not policy._select_bearing_observation(SimpleNamespace(time_s=stamp),np.zeros(3))


def test_inconsistent_detections_do_not_make_a_direction(policy):
    hints(policy);policy.bearing_guide.views[0]['relative_yaw']=math.pi
    assert not policy._select_bearing_observation(SimpleNamespace(time_s=2.),np.zeros(3))


def test_observation_prefix_is_short_and_does_not_modify_occupancy(policy):
    hints(policy);before=policy.grid.occupied.copy()
    assert policy._select_bearing_observation(SimpleNamespace(time_s=2.),np.zeros(3))
    assert np.linalg.norm(policy.transit_path[-1])<=.6+1e-8
    assert np.array_equal(before,policy.grid.occupied)
    assert all(policy.circle.segment(a,b) for a,b in zip(policy.transit_path[:-1],policy.transit_path[1:]))


def test_blocked_bearing_cannot_authorize_translation(policy):
    hints(policy)
    # Wall ahead still leaves the current rotation circle unobstructed.
    cell=policy.grid.cells(np.array([[.5,0]]))[0]
    policy.grid.occupied[cell[0],:,0]=True;policy.grid.revision+=1
    assert policy._refresh_circle().clear(np.zeros(3))
    assert not policy._select_bearing_observation(SimpleNamespace(time_s=2.),np.zeros(3))


def test_bearing_is_reanchored_after_graph_correction(policy):
    hints(policy)
    policy.odometry.source_pose=lambda a,q:np.array([1.,2.,math.pi/2])
    assert policy._select_bearing_observation(SimpleNamespace(time_s=2.),np.array([1,2,math.pi/2]))
    goal=policy.transit_path[-1]
    assert goal[1]>2.15 and abs(goal[0]-1)<.1


def test_actual_mask_without_depth_retains_original_source_anchor(policy):
    k=policy.adapter.kr
    rgb=np.zeros((int(2*k[1,2]),int(2*k[0,2]),3),np.uint8)
    mask=np.zeros(rgb.shape[:2],bool);cy,cx=map(int,[k[1,2],k[0,2]])
    mask[cy-10:cy+10,cx-10:cx+10]=True
    source=SemanticSource(SimpleNamespace(sequence=7,time_s=1.,rgb=rgb),41,(.2,.3,.4),'board',policy.epoch)
    assert policy.bearing_guide.observe(source,[dict(mask=mask,score=.9)])
    view=policy.bearing_guide.views[-1]
    assert view['anchor']==41 and np.allclose(view['pose'],[.2,.3,.4])
    assert not policy.bearing_guide.observe(source,[dict(mask=mask,score=.9)])
    assert policy.target.fix is None


def test_pivot_wait_retains_route_and_resumes_only_with_measured_reference(policy):
    route=np.array([[0,0],[.5,0]]);policy.transit_path=route;policy.transit_role='exploration'
    policy.odometry.navigation_pivot_diagnostic=dict(enabled=False)
    pose=np.array([0,0,math.pi/2])
    assert not policy._travel(SimpleNamespace(time_s=2.),pose,True).any()
    assert policy.status=='v3_wait_for_settled_pivot_reference' and policy.transit_path is route
    policy.odometry.navigation_pivot_diagnostic=dict(enabled=True)
    command=policy._travel(SimpleNamespace(time_s=2.1),pose,True)
    assert command[0]==0 and command[1]<0


def test_original_stop_interval_and_reference_both_required(policy):
    odom=policy.odometry;odom.allow_navigation_pivot=True
    command=np.array([0.,.4])
    for i in range(6):
        stamp=i*.1
        odom.reference=(None,None,None,stamp-.1)
        enabled=odom.navigation_pivot_allowed(stamp,[0,0],[0,0])
        assert policy._waiting_for_pivot_reference(command)==(not enabled)
        assert enabled==(i>=5)
    odom.reference=(None,None,None,.5)
    assert not odom.navigation_pivot_allowed(.6,[.001,0],[0,0])
    assert policy._waiting_for_pivot_reference(command)


def test_forward_motion_does_not_wait_for_stationary_constraint(policy):
    policy.odometry.navigation_pivot_diagnostic=dict(enabled=False)
    assert not policy._waiting_for_pivot_reference(np.array([.12,.03]))


def test_metric_target_still_preempts_bearing_observation(policy):
    hints(policy);policy.transit_role='bearing_observation';policy.transit_path=np.array([[0,0],[.6,0]])
    policy.target=SimpleNamespace(fix=dict(time_s=2.,sequence=20),complete_anchor=True,
        candidate_pose=lambda d,o:np.array([0.,.8,math.pi/2]))
    policy._travel(SimpleNamespace(time_s=2.),np.zeros(3),True)
    assert policy.transit_role=='target' and policy.dock_plan is not None
