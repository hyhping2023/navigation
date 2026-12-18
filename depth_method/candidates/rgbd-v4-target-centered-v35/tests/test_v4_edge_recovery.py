"""Fresh orientation and escape regressions, including native motion checks."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.edge_recovery_policy import EdgeRecoveryPolicy
from rgbd_v4.surface_edge import StoppedEdge, SurfaceEdgeReference
from rgbd_v4.edge_recovery_config import REVISION, SETTINGS
from rgbd_v4.range_aware_config import SETTINGS as PARENT_SETTINGS
from rgbd_v4.receiver import V4Receiver


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.edge_recovery_policy as module
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v20.json')


@pytest.fixture
def policy(config):
    p=EdgeRecoveryPolicy(config,'board');p.stage=2;p.phase='transit'
    yield p
    p.shutdown()


def frame(seq=1,stamp=100.):return SimpleNamespace(sequence=seq,time_s=stamp)


def model(yaw=0.):
    n=-np.array([math.cos(yaw),math.sin(yaw)])
    return dict(point=np.array([1.,0.]),normal=n,tangent=np.array([-n[1],n[0]]),
        yaw=yaw,span_m=.6,residual_m=.002,height_m=.85,points=100)


@pytest.fixture
def local(config,monkeypatch):
    graph=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,pose:pose)
    monkeypatch.setattr(SurfaceEdgeReference,'models',lambda self,f,p,t,n:[model(f.yaw)])
    return StoppedEdge(config,None,graph)


def observe(local,seq,stamp,yaw=0.,stopped=True,pose=None):
    f=SimpleNamespace(sequence=seq,time_s=stamp,yaw=yaw)
    local.observe(f,np.zeros(3) if pose is None else pose,np.array([1.,0.,.85]),stopped)


def test_old_wrong_front_does_not_bias_independent_local_pair(local):
    observe(local,1,1.,.27);observe(local,2,1.2,.28)
    assert local.ready(1.2)
    assert local.reference.diagnostics(np.zeros(3),1.2)['yaw_error_rad']>.26
    assert local.last['sequences']==[1,2]


@pytest.mark.parametrize('kind',['duplicate','too_soon','turning','translated','yaw_changed','different_edge','old_source'])
def test_nonindependent_or_inconsistent_pair_cannot_authorize_arrival(local,kind):
    observe(local,1,1.)
    seq=1 if kind=='duplicate' else 2
    stamp=1.1 if kind=='too_soon' else 4. if kind=='old_source' else 1.2
    pose=np.array([.02 if kind=='translated' else 0.,0.,.02 if kind=='yaw_changed' else 0.])
    observe(local,seq,stamp,.2 if kind=='different_edge' else 0.,kind!='turning',pose)
    assert not local.ready(stamp)


def test_local_commit_stays_stable_without_restamping_and_then_expires(local):
    observe(local,1,1.);observe(local,2,1.2)
    observe(local,3,1.4,.2)
    assert local.reference.current()['time_s']==1.2
    assert abs(local.reference.current()['yaw'])<1e-9
    assert not local.ready(3.3)
    observe(local,4,3.3,.2);assert not local.ready(3.3)
    observe(local,5,3.5,.21);assert local.ready(3.5)


def test_missing_surface_resets_pending(local,monkeypatch):
    observe(local,1,1.)
    monkeypatch.setattr(SurfaceEdgeReference,'models',lambda *args:[])
    observe(local,2,1.3)
    assert local.pending is None and not local.ready(1.3)


def test_stale_global_edge_cannot_reach_arrival_branch(policy):
    policy.stage=3;policy.phase='entry_turn'
    policy.edge_diagnostic=dict(valid=False,map_reference_valid=True,yaw_error_rad=0.)
    command=policy._align(frame(),np.zeros(3),True)
    assert not command.any() and not policy.terminal
    assert not policy.arrival_result['eligible']


def prepare_map(policy,kind='free'):
    p=policy;p.grid.time=100.;p.grid.current_pose=np.zeros(3)
    p.grid.stable_free_at.fill(10.);p.grid.local_free_at.fill(-np.inf)
    p.grid.occupied.fill(False);p.checker.anchor=None
    # A corner of the rotation circle is occupied; the padded body is clear.
    ij=p.grid.cells(np.array([[.16,.41]]))[0]
    p.grid.occupied[ij[0],ij[1],0]=True
    behind=p.grid.cells(np.array([[-.4,0.]]))[0];q=(*behind,0)
    if kind=='obstacle':p.grid.occupied[q]=True
    elif kind=='unknown':p.grid.stable_free_at[q]=-np.inf
    elif kind=='expired':p.grid.stable_free_at.fill(-np.inf)
    elif kind=='dirty':p.grid.dirty_mask[q]=True
    p.grid.revision+=1;p.odometry.stationary_rotation=False
    return p


def test_blocked_circle_can_select_native_certified_short_retreat(policy):
    p=prepare_map(policy)
    assert not p._refresh_circle().clear(np.zeros(3))
    command=p._travel(frame(),np.zeros(3),True)
    assert command[0]<0 and command[1]==0
    assert p.recovery.attempts==1
    assert p.transit_clearance_diagnostic['reason']=='v20_bounded_body_recovery_and_all_early_brakes'
    assert p._gate(np.zeros(3),command)
    assert p._refresh_circle().clear(p.transit_path[-1])


@pytest.mark.parametrize('kind',['obstacle','unknown','expired','dirty'])
def test_retreat_never_authorizes_unproven_body_volume(policy,kind):
    p=prepare_map(policy,kind)
    command=p._travel(frame(),np.zeros(3),True)
    assert command[0]==0 and p._body_recovery is None
    assert p.recovery.attempts==0


def test_blocked_turn_does_not_spend_recovery_budget(policy):
    p=prepare_map(policy)
    p.recovery.reject('blocked_circle',99.,np.zeros(3),None,{})
    for i in range(50):
        command=p._reobserve(frame(i+1,100.+i*.1),np.zeros(3),True)
        assert not command.any()
    assert p.recovery.attempts==0 and p.reobserve is None
    assert p.status=='v20_reobservation_motion_unavailable'


def test_denied_retreat_command_does_not_consume_attempt(policy,monkeypatch):
    p=prepare_map(policy);assert p._select_body_recovery(frame(),np.zeros(3))
    monkeypatch.setattr(p,'_gate',lambda *args:False)
    assert not p._follow_body_recovery(frame(),np.zeros(3),True).any()
    assert p.recovery.attempts==0 and not p._body_recovery['issued']


def test_admitted_retreat_is_one_attempt_across_frames(policy):
    p=prepare_map(policy);command=p._travel(frame(),np.zeros(3),True)
    assert command[0]<0
    p._follow_body_recovery(frame(2,100.1),np.zeros(3),False)
    assert p.recovery.attempts==1


@pytest.mark.parametrize('change',['translation','yaw','graph','epoch','forward','turn','speed','path'])
def test_body_recovery_authority_is_bounded_to_its_route(policy,change):
    p=prepare_map(policy);assert p._select_body_recovery(frame(),np.zeros(3))
    pose=np.zeros(3);command=np.array([-.03,0.])
    if change=='translation':pose[0]=-.4
    if change=='yaw':pose[2]=.2
    if change=='graph':p.odometry.correction_revision+=1
    if change=='epoch':p.grid.geometry_epoch+=1
    if change=='forward':command[0]=.03
    if change=='turn':command[1]=.1
    if change=='speed':command[0]=-.06
    if change=='path':p.transit_path=p.transit_path.copy()
    assert not p._body_recovery_in_scope(pose,command)


def test_new_obstacle_revokes_retreat_on_next_native_lease(policy):
    p=prepare_map(policy);assert p._travel(frame(),np.zeros(3),True)[0]<0
    ij=p.grid.cells(np.array([[-.33,0.]]))[0];p.grid.occupied[ij[0],ij[1],0]=True
    p.grid.revision+=1
    assert not p._follow_body_recovery(frame(2,100.1),np.zeros(3),True).any()


def test_retreat_waits_for_localization_translation_handover(policy,monkeypatch):
    p=prepare_map(policy);p.odometry.stationary_rotation=True
    monkeypatch.setattr(p.odometry,'translation_handover_ready',lambda f:False)
    assert not p._travel(frame(),np.zeros(3),True).any()
    assert p.recovery.attempts==0 and p.status=='v20_observe_before_body_recovery'


def test_clear_circle_exit_brakes_before_replanning(policy):
    p=prepare_map(policy);assert p._travel(frame(),np.zeros(3),True)[0]<0
    pose=np.array([-.2,0.,0.])
    assert not p._follow_body_recovery(frame(2,100.1),pose,False).any()
    assert p._body_recovery is not None
    assert not p._follow_body_recovery(frame(3,100.2),pose,True).any()
    assert p._body_recovery is None and p.recovery.attempts==1


def test_forward_recovery_is_considered_when_reverse_has_no_clear_endpoint(policy):
    p=prepare_map(policy)
    p.grid.occupied.fill(False)
    ij=p.grid.cells(np.array([[-.16,.41]]))[0]
    p.grid.occupied[ij[0],ij[1],0]=True;p.grid.revision+=1
    assert not p._refresh_circle().clear(np.zeros(3))
    command=p._travel(frame(),np.zeros(3),True)
    assert command[0]>0 and command[1]==0
    assert p._body_recovery['direction']==1 and not p._reverse_route
    assert p._gate(np.zeros(3),command)
    assert not p._body_recovery_in_scope(np.zeros(3),-command)


def test_no_clear_signed_endpoint_keeps_stop_without_spending_recovery(policy):
    p=prepare_map(policy)
    ij=p.grid.cells(np.array([[-.16,.41]]))[0]
    p.grid.occupied[ij[0],ij[1],0]=True;p.grid.revision+=1
    command=p._travel(frame(),np.zeros(3),True)
    assert not command.any() and p._body_recovery is None and p.recovery.attempts==0


def test_config_keeps_original_numeric_limits():assert SETTINGS==PARENT_SETTINGS


@pytest.mark.parametrize('kind',['valid','uncertified','long_route','old_revision'])
def test_receiver_requires_registered_bounded_certified_reverse(config,kind):
    from test_v4_view_refresh import packet
    p=packet(method_revision=REVISION,policy_revision=REVISION)
    if kind=='uncertified':p['all_early_brakes_certified']=False
    if kind=='long_route':p['v4']['stage2_reverse']['path_length_m']=1.
    if kind=='old_revision':p['policy_revision']='rgbd-v4-target-centered-dev-v19'
    assert V4Receiver(config,'test').offer(p,1.)==(kind=='valid')


def test_native_factory_loads_actual_v20_controller(config):
    import rgbd_v4.edge_recovery_policy as module
    path=Path(module.__file__).parents[1]/'scripts/run_femto_nav3d_native.py'
    tree=ast.parse(path.read_text())
    setup=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and
        isinstance(n.test,ast.Call) and ast.unparse(n.test)=="config['development']['stage2_navigation'].get('v4', {}).get('enabled')")
    namespace=dict(config=config)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[setup],type_ignores=[])),str(path),'exec'),namespace)
    assert namespace['FemtoPolicy'] is EdgeRecoveryPolicy
    assert namespace['FemtoReceiver'] is V4Receiver
