"""A known complete view is reusable only with bounded, fresh depth support."""
import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.completed_view_bridge import CompletedViewBridge
from rgbd_v4.completed_view_config import SETTINGS,PROFILE
from rgbd_v4.operable import OperablePolicy
import rgbd_v4.operable as module


def source():
    return dict(sequence=100,time_s=10.,horizontal_complete=True,depth_points=100,
        source_point_base=[.8,0.,.7],category='sink')


def bridge(**changes):
    ref=source();ref.update(changes)
    return CompletedViewBridge(SETTINGS,PROFILE,np.zeros(3),10.1,(720,1280,3),ref,True)


def frame(stamp=12.3,sequence=123):
    return SimpleNamespace(time_s=stamp,sequence=sequence,rgb=np.zeros((720,1280,3),np.uint8))


def live():
    return dict(valid=False,source_sequence=100,source_time_s=10.,horizontal_complete=True,
        pixel=[640.,360.],point_base=[.8,0.,.7],center_error=0.)


def gap(stamp):
    return dict(valid=True,associated_with_target=True,source_time_s=stamp,
        target_support_distance_m=.02,points=100,front_gap_m=.4)


@pytest.mark.parametrize('mode',['cropped','moving','source_before_stop'])
def test_capture_requires_complete_stopped_source(mode):
    ref=source();ref['horizontal_complete']=mode!='cropped'
    with pytest.raises(ValueError):
        CompletedViewBridge(SETTINGS,PROFILE,np.zeros(3),10.1,(720,1280,3),ref,mode!='moving',
            10.05 if mode=='source_before_stop' else 10.)


def test_old_semantic_source_cannot_be_restamped_as_a_new_complete_view():
    with pytest.raises(ValueError):
        CompletedViewBridge(SETTINGS,PROFILE,np.zeros(3),13.,(720,1280,3),source(),True)


def test_two_independent_current_depth_sources_are_required():
    b=bridge()
    assert not b.observe(frame(),np.zeros(3),source(),live(),gap(12.3),True,True)
    assert not b.observe(frame(12.4,124),np.zeros(3),source(),live(),gap(12.4),True,True)
    assert b.observe(frame(12.5,125),np.zeros(3),source(),live(),gap(12.5),True,True)
    assert b.diagnostics()['source_time_s']==10.
    assert len(b.support)==2 and not b.diagnostics()['free_space_authority']


def test_repeated_frame_is_not_independent_geometry():
    b=bridge()
    assert not b.observe(frame(),np.zeros(3),source(),live(),gap(12.3),True,True)
    assert not b.observe(frame(12.6,123),np.zeros(3),source(),live(),gap(12.6),True,True)
    assert len(b.support)==1


@pytest.mark.parametrize('mode',['missing','unassociated','future'])
def test_unmeasured_or_future_depth_cannot_enable_handover(mode):
    g=gap(12.3)
    if mode=='missing':g['valid']=False
    if mode=='unassociated':g['associated_with_target']=False
    if mode=='future':g['source_time_s']=12.4
    b=bridge()
    assert not b.observe(frame(),np.zeros(3),source(),live(),g,True,True)
    assert not b.support


@pytest.mark.parametrize('mode',['reference_changed','outside_translation_bound'])
def test_source_change_or_excess_motion_invalidates_bridge(mode):
    ref=source();pose=np.zeros(3)
    if mode=='reference_changed':ref['source_point_base']=[.85,0.,.7]
    if mode=='outside_translation_bound':pose[0]=.241
    b=bridge()
    assert not b.in_scope(12.3,pose,ref)


def test_budget_is_measured_from_original_semantic_time():
    b=bridge()
    assert b.in_scope(34.,np.zeros(3),source())
    assert not b.in_scope(34.01,np.zeros(3),source())


@pytest.fixture
def policy(monkeypatch):
    import sys
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    cfg=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v15.json')
    p=OperablePolicy(cfg,'sink')
    p.edge.current=lambda:dict(yaw=0.)
    p._mapped_edge_ready=lambda:True
    p.target.fix=source();p.target.source=dict(anchor=0,pose=np.zeros(3),point=np.array([.8,0.,.7]))
    p.target.identity_seen_s=10.;p.target.live=lambda pose,stamp:live()
    p.completed_view_bridge=bridge();p.target.begin_local_reference(10.1)
    p.stage=2;p.phase='transit';p.staging_orientation=dict(started_s=12.,observe_since_s=12.2)
    monkeypatch.setattr(module,'measured_gap',lambda f,*args:gap(f.time_s))
    yield p
    p.shutdown()


def test_policy_handover_uses_geometry_without_relocking_or_restamping(policy):
    assert not policy._orient_staging(frame(),np.zeros(3),True).any()
    assert policy.stage==2 and policy.status=='v4_completed_view_depth_wait'
    assert not policy._orient_staging(frame(12.5,125),np.zeros(3),True).any()
    assert policy.stage==3 and policy.status=='v4_completed_view_depth_handover'
    assert policy.target.fix['time_s']==10.
    assert policy.target.local_reference['source_time_s']==10.
    assert policy.target.local_reference['started_s']==12.5
    assert len(policy.completed_view_bridge_receipt['current_depth_sources'])==2


def test_missing_current_depth_returns_to_original_observation(policy,monkeypatch):
    monkeypatch.setattr(module,'measured_gap',lambda *args:dict(valid=False))
    policy._orient_staging(frame(),np.zeros(3),True)
    policy._orient_staging(frame(15.4,154),np.zeros(3),True)
    assert policy.stage==2 and policy.completed_view_bridge is None
    assert policy.target.local_reference is None and policy.target.fix['time_s']==10.


def test_next_goal_cannot_inherit_previous_workarea_bridge(policy):
    policy.reset_goal_observation('board')
    assert policy.completed_view_bridge is None and policy.completed_view_bridge_receipt is None
    assert policy.target.local_reference is None and policy.target.fix is None


def test_completed_aim_is_frozen_during_short_staging_relocation(policy):
    before=copy.deepcopy(policy.target.fix)
    assert not policy.target.update_native(frame(),np.zeros(3),[])
    assert policy.target.fix==before
    assert policy.target.association_diagnostics['reason']=='committed_local_target_reference_preserved'
