"""Retained semantic identity must not freeze the current measured docking range."""
from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_docking3d import AnchoredSurfaceTracker
from femto_dev.stage2_support_geometry import associate_support_patch
from femto_dev.stage2_slam import compose,move_points
from test_nav3d_preemptive_observation import fixture
from test_nav3d_view_execution_budgets import activate_paused_support


def setup():
    config=load_nav3d();settings=config['development']['stage2_navigation']['current_support_geometry']
    graph=SimpleNamespace(anchor_id=1,source_pose=lambda anchor,pose:np.asarray(pose))
    tracker=AnchoredSurfaceTracker(config,'board',None,graph)
    fix=dict(center=np.array([1.8,.4,.87]),surface=np.array([1.58,.4,.81]),normal=np.array([-1.,0.]),
        finite_edge_tangent_interval_m=[-.6,.6],surface_source_height_range_m=[.78,.84],
        finite_surface_validated=True,time_s=0.,sequence=0,geometry_source_time_s=0.,geometry_source_sequence=0)
    tracker.fix=deepcopy(fix);tracker.complete_anchor=True
    y,z=np.meshgrid(np.linspace(-.5,-.15,50),np.linspace(.78,.84,9),indexing='ij')
    points=np.column_stack((np.full(y.size,1.5),y.ravel(),z.ravel()))
    measured=associate_support_patch(points,fix,np.zeros(3),config,settings)
    assert measured is not None
    observer=tracker.current_support
    observer.source=dict(measured,anchor_id=1,source_pose=np.zeros(3),time_s=10.,sequence=100,pose_budget=.01)
    observer.now=10.;observer.budget=.01
    return config,settings,tracker,fix,points


def test_partial_visible_patch_refreshes_range_without_moving_or_confirming_semantic_center():
    config,settings,tracker,fix,points=setup()
    assert points[:,1].max()<fix['center'][1]
    goal=tracker.candidate_pose(.12,0.)
    front=max(b['center'][0]+b['size'][0]/2 for b in config['robot']['collision_boxes_base'])
    assert abs(goal[0]-(1.5-front-.12))<1e-8 and abs(goal[1]-.4)<1e-8
    assert np.array_equal(tracker.fix['center'],fix['center']) and tracker.fix['time_s']==0.
    assert not tracker.confirmed(10.) and not tracker.observations


@pytest.mark.parametrize('kind',['wrong_normal','disjoint_edge','horizontal'])
def test_unrelated_or_horizontal_patch_cannot_be_associated(kind):
    config,settings,tracker,fix,points=setup()
    if kind=='wrong_normal':
        x,z=np.meshgrid(np.linspace(1.4,1.75,50),np.linspace(.78,.84,9),indexing='ij')
        points=np.column_stack((x.ravel(),np.zeros(x.size),z.ravel()))
    elif kind=='disjoint_edge':points[:,1]+=2.
    else:
        x,y=np.meshgrid(np.linspace(1.4,1.7,50),np.linspace(-.5,0.,20),indexing='ij')
        points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.81)))
    assert associate_support_patch(points,fix,np.zeros(3),config,settings) is None


def test_geometry_expires_without_refreshing_semantics_or_borrowing_motion_budget():
    _,_,tracker,fix,_=setup();observer=tracker.current_support
    assert observer.planning_geometry(fix)['sequence']==100
    observer.now=10.7;assert observer.planning_geometry(fix) is None
    observer.now=10.2;observer.budget=.04;assert observer.planning_geometry(fix) is None
    observer.budget=.01;observer.now=61.
    observer.source['time_s']=61.
    assert observer.planning_geometry(fix) is None  # Geometry cannot renew semantic memory.


def test_current_complete_semantic_geometry_is_retained_until_its_own_age_limit():
    config,settings,tracker,fix,_=setup()
    tracker.fix.update(time_s=9.8,geometry_source_time_s=9.8)
    assert tracker.current_support.planning_geometry(tracker.fix) is None
    front=max(b['center'][0]+b['size'][0]/2 for b in config['robot']['collision_boxes_base'])
    assert abs(tracker.candidate_pose(.12,0.)[0]-(1.58-front-.12))<1e-8
    tracker.current_support.now=10.5
    assert tracker.current_support.planning_geometry(tracker.fix) is not None


def test_semantic_center_and_current_plane_keep_their_separate_graph_anchors():
    config,settings,tracker,fix,_=setup()
    tracker.source_fix=deepcopy(fix);tracker.source_anchor=0;tracker.source_pose=np.zeros(3)
    tracker.source_endpoints=np.array([[1.58,-.6,.81],[1.58,.6,.81]])
    deltas=[np.array([.03,.02,.01]),np.array([-.02,.04,-.03])]
    tracker.slam.source_pose=lambda anchor,pose:compose(deltas[anchor],pose)
    tracker.reanchor()
    center=move_points(fix['center'][None,:],deltas[0])[0]
    source=tracker.current_support.source
    plane=move_points(source['surface'][None,:],deltas[1])[0]
    c,s=math.cos(deltas[1][2]),math.sin(deltas[1][2]);normal=np.array([[c,-s],[s,c]])@source['normal']
    expected=center[:2]-normal*(normal@(center[:2]-plane[:2]))
    front=max(b['center'][0]+b['size'][0]/2 for b in config['robot']['collision_boxes_base'])
    goal=tracker.candidate_pose(.12,0.)
    assert np.allclose(goal[:2],expected+normal*(front+.12))
    assert tracker.fix['geometry_source_sequence']==0 and source['sequence']==100


def test_recent_cropped_confirmation_cannot_authorize_forward_using_stale_geometry():
    p,g=fixture();_,_,_,fix,_=setup()
    p.approach_corridor_prepared=True
    p.target.fix=deepcopy(fix);p.target.complete_anchor=True
    p.target.fix.update(time_s=10.,sequence=100,cropped=True,geometry_reused=True)
    pose=np.array([1.,.4,0.]);command=np.array([.03,0.])
    assert not p._guard_current_support_range(SimpleNamespace(time_s=10.),pose,command).any()
    assert p.status=='nav3d_current_support_measurement_required'
    p.target.fix['geometry_source_time_s']=9.8
    assert np.array_equal(p._guard_current_support_range(SimpleNamespace(time_s=10.),pose,command),command)


def test_entry_transit_keeps_body_certification_while_precision_still_requires_current_range():
    p,g=fixture();_,_,_,fix,_=setup()
    p.target.fix=deepcopy(fix);p.target.complete_anchor=True
    p.target.fix.update(time_s=10.,sequence=100,cropped=True,geometry_reused=True)
    pose=np.array([1.,.4,0.]);command=np.array([.03,0.]);frame=SimpleNamespace(time_s=10.)
    p.stage=2;p.approach_corridor_prepared=False
    assert np.array_equal(p._guard_current_support_range(frame,pose,command),command)
    p.stage=3
    assert not p._guard_current_support_range(frame,pose,command).any()


def test_map_interruption_resumes_the_paused_support_clock_once(monkeypatch):
    p,g=activate_paused_support(monkeypatch)
    p._resume_support_advance_clock(SimpleNamespace(time_s=3.))
    started=p.semantic_search_state['started']
    p._resume_support_advance_clock(SimpleNamespace(time_s=4.))
    assert started==2. and p.semantic_search_state['started']==2.
    assert p.view_total_s==0.  # The interruption caller accounts actual view time separately.
