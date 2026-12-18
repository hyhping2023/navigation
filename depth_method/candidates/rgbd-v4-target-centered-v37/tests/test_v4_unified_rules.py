"""Counterexamples from the v20 audit, plus denied-motion regression checks."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.unified_policy import UnifiedWorkareaPolicy
from rgbd_v4.associated_surface import associated_points, AssociatedSurfaceEdge
from rgbd_v4.edge_reference import fit_front_edges
from rgbd_v4.action_budget import ActionBudget
from rgbd_v4.unified_config import REVISION, PROFILE, SETTINGS, RETIRED_PROFILE, RETIRED_SETTINGS
from rgbd_v4.edge_recovery_config import PROFILE as OLD_PROFILE, SETTINGS as OLD_SETTINGS
from rgbd_v4.receiver import V4Receiver


def frame(seq=1,stamp=100.):return SimpleNamespace(sequence=seq,time_s=stamp)


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.unified_policy as module
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v21.json')


@pytest.fixture
def policy(config):
    p=UnifiedWorkareaPolicy(config,'board');p.stage=2;p.phase='transit'
    p.grid.time=100.;p.grid.current_pose=np.zeros(3)
    p.grid.stable_free_at.fill(10.);p.grid.local_free_at.fill(-np.inf)
    p.grid.occupied.fill(False);p.checker.anchor=None
    p.odometry.stationary_rotation=False;p.grid.revision+=1
    yield p
    p.shutdown()


def occupy(p,x,y):
    i,j=p.grid.cells(np.array([[x,y]]))[0]
    p.grid.occupied[i,j,0]=True;p.grid.revision+=1


def panel(center,yaw,width,height,nx,nz):
    tangent=np.array([-math.sin(yaw),math.cos(yaw)])
    along,z=np.meshgrid(np.linspace(-width/2,width/2,nx),np.linspace(*height,nz))
    xy=np.array(center)[None,:]+along.ravel()[:,None]*tangent
    return np.column_stack([xy,z.ravel()])


def test_nearby_larger_panel_cannot_replace_semantic_support_front(policy):
    own=panel([.85,0.],0.,.32,(.81,.89),24,8)
    nearby=panel([.8,.25],math.radians(30),.7,(.65,1.05),50,24)
    cloud=np.vstack([own,nearby]);target=[1.,0.,.85]
    old=fit_front_edges(cloud,target,[0.,0.],policy.op)[0]
    selected=associated_points(cloud,own,policy.op['region_update_limit_m'])
    new=fit_front_edges(selected,target,[0.,0.],policy.op)[0]
    assert abs(math.degrees(old['yaw'])-30)<1
    assert abs(math.degrees(new['yaw']))<3


@pytest.mark.parametrize('reason',['missing','wrong_category','old','future'])
def test_no_unassociated_edge_fallback(policy,reason):
    if reason!='missing':
        policy.target.surface_source=dict(category='sink' if reason=='wrong_category' else 'board',
            time_s=101. if reason=='future' else 90.)
    assert policy.edge.models(frame(),np.zeros(3),[1.,0.,.85],None)==[]


def test_no_current_depth_is_never_invented_from_source():
    assert len(associated_points(np.empty((0,3)),np.ones((100,3)),.04))==0


def model(yaw=0.,x=1.):
    n=-np.array([math.cos(yaw),math.sin(yaw)])
    return dict(point=np.array([x,0.]),normal=n,tangent=np.array([-n[1],n[0]]),
        yaw=yaw,span_m=.6,residual_m=.002,height_m=.85,points=100)


def fit_reference(p,monkeypatch,yaw,start=1.):
    monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:pose)
    monkeypatch.setattr(AssociatedSurfaceEdge,'models',lambda *args:[model(yaw)])
    edge=p._new_edge_reference()
    edge.update(frame(1,start),np.zeros(3),[1.,0.,.85])
    edge.update(frame(2,start+.3),np.zeros(3),[1.,0.,.85])
    return edge


def test_local_reference_permanently_replaces_planning_geometry(policy,monkeypatch):
    p=policy;p.edge=fit_reference(p,monkeypatch,0.)
    new=fit_reference(p,monkeypatch,.3,99.)
    p.transit_path=np.array([[0.,0.],[.5,0.]])
    p._signed_path=p.transit_path;p._reverse_route=True
    p.recovery.select('reobserve',frame(),yaw=.22)
    p.recovery.attempts=1
    p._commit_surface_reference(new,frame())
    assert p.edge is new and p.edge.current()['yaw']==pytest.approx(.3)
    assert p.transit_path is None and p._signed_path is None
    assert p.recovery.active is None and p.recovery.attempts==1
    assert p.geometry_version==1


def test_minor_front_refresh_does_not_discard_valid_plan(policy,monkeypatch):
    p=policy;p.edge=fit_reference(p,monkeypatch,0.)
    new=fit_reference(p,monkeypatch,.01,99.)
    path=np.array([[0.,0.],[.5,0.]]);p.transit_path=path
    p._commit_surface_reference(new,frame())
    assert p.transit_path is path and p.geometry_version==0 and p.edge is new


def test_front_change_during_entry_requests_existing_trace_return(policy,monkeypatch):
    p=policy;p.edge=fit_reference(p,monkeypatch,0.)
    new=fit_reference(p,monkeypatch,.3,99.)
    p.stage=3;p.phase='entry';p.dock_plan=object()
    calls=[];monkeypatch.setattr(p,'_request_entry_recovery',calls.append)
    p._commit_surface_reference(new,frame())
    assert calls==['associated_front_geometry_changed'] and p.dock_plan is not None


def test_stale_global_geometry_cannot_authorize_arrival(policy):
    p=policy;p.stage=3;p.phase='entry_turn'
    command=p._align(frame(),np.zeros(3),True)
    assert not command.any() and not p.terminal and not p.arrival_result['eligible']


@pytest.mark.parametrize('kind',['view_turn','reobserve','view_retreat','body_recovery'])
def test_selected_or_issued_but_not_applied_action_is_not_charged(policy,kind):
    b=policy.recovery;assert b.select(kind,frame())
    b.issue(frame(),[0.,.2]);assert b.attempts==0
    b.observe_applied(frame(2,100.1),[0.,0.]);assert b.attempts==0
    b.finish('timed_out',103.);assert b.attempts==0


@pytest.mark.parametrize('feedback',[[0.,0.],[0.,-.1],[0.,.004],[.03,0.]])
def test_feedback_must_match_actual_requested_motion(policy,feedback):
    b=policy.recovery;b.select('view_turn',frame());b.issue(frame(),[0.,.2])
    b.observe_applied(frame(2,100.1),feedback)
    assert b.attempts==0


def test_applied_action_charged_once_even_when_cancelled(policy):
    b=policy.recovery;b.select('reobserve',frame());b.issue(frame(),[0.,.2])
    b.finish('geometry_changed',100.)
    b.observe_applied(frame(2,100.1),[0.,.1])
    b.observe_applied(frame(3,100.2),[0.,.1])
    assert b.attempts==1 and b.active is None


def test_repeated_commands_are_one_attempt_and_limit_is_preserved(policy):
    b=policy.recovery
    for i in range(3):
        assert b.select('reobserve',frame(10*i,100.+i))
        for j in range(3):
            b.issue(frame(10*i+j,100.+i+j*.1),[0.,.2])
            b.observe_applied(frame(10*i+j+1,100.+i+(j+1)*.1),[0.,.1])
        assert b.attempts==i+1
        b.finish('completed',101.+i)
    assert not b.select('reobserve',frame(99,110.))


@pytest.mark.parametrize('denial',['pivot','gate','handover'])
def test_recovery_waiting_does_not_spend_budget(policy,monkeypatch,denial):
    p=policy
    if denial=='handover':
        occupy(p,.16,.41);assert p._select_body_recovery(frame(),np.zeros(3))
        p.odometry.stationary_rotation=True
        monkeypatch.setattr(p.odometry,'translation_handover_ready',lambda f:False)
    else:
        p.recovery.select('reobserve',frame(),yaw=.22)
        monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda c:denial=='pivot')
        if denial=='gate':monkeypatch.setattr(p,'_gate',lambda *args:False)
    for i in range(40):
        assert not p._execute_action(frame(i+1,100.+i*.1),np.zeros(3),True).any()
    assert p.recovery.attempts==0 and p.recovery.active['issued_s'] is None


def test_timeout_is_distinct_from_completion(policy,monkeypatch):
    p=policy;p.recovery.select('reobserve',frame(),yaw=.22)
    monkeypatch.setattr(p,'_waiting_for_pivot_reference',lambda c:False)
    assert p._execute_action(frame(),np.zeros(3),True)[1]>0
    assert not p._execute_action(frame(40,104.),np.zeros(3),True).any()
    assert p.recovery.events[-1]['reason']=='recovery_timed_out'
    assert p.recovery.attempts==0


def test_shorter_route_is_found_when_both_24cm_endpoints_are_blocked(policy):
    p=policy;occupy(p,.16,.41);occupy(p,-.65,.025)
    circle=p._refresh_circle();pose=np.zeros(3)
    assert not circle.clear([-.24,0.,0.],.015) and not circle.clear([.24,0.,0.],.015)
    assert p._select_body_recovery(frame(),pose)
    length=np.linalg.norm(p.transit_path[-1]-p.transit_path[0])
    assert 0<length<.24 and circle.clear(p.transit_path[-1],.015)
    cmd=p._execute_action(frame(),pose,True)
    assert cmd[0]==-.03 and p._gate(pose,cmd) and p.recovery.attempts==0


@pytest.mark.parametrize('change',['graph','epoch','path','yaw','translation'])
def test_recovery_path_authority_revoked_on_reference_change(policy,change):
    p=policy;occupy(p,.16,.41);assert p._select_body_recovery(frame(),np.zeros(3))
    pose=np.zeros(3)
    if change=='graph':p.odometry.correction_revision+=1
    elif change=='epoch':p.grid.geometry_epoch+=1
    elif change=='path':p.transit_path=p.transit_path.copy()
    elif change=='yaw':pose[2]=.2
    else:pose[1]=.1
    assert not p._execute_action(frame(),pose,True).any()
    assert p.recovery.active is None and p.recovery.attempts==0


def test_full_circle_does_not_override_certified_small_entry_turn(policy):
    p=policy;occupy(p,.16,.41);p.stage=3;p.phase='entry_turn'
    assert not p._refresh_circle().clear(np.zeros(3))
    assert p._gate(np.zeros(3),np.array([0.,.03]))
    assert p.transit_clearance_diagnostic['execution_geometry']=='actual_full_height_body_and_all_early_brakes'


@pytest.mark.parametrize('kind',['occupied','unknown','expired','dirty'])
def test_unproven_body_space_still_blocks_native_gate(policy,kind):
    p=policy;p.stage=3;p.phase='entry_turn'
    assert p._gate(np.zeros(3),np.array([0.,.03]))
    i,j=p.grid.cells(np.array([[.2,0.]]))[0]
    if kind=='occupied':p.grid.occupied[i,j,0]=True
    elif kind in ('unknown','expired'):p.grid.stable_free_at[i,j,0]=-np.inf
    else:p.grid.dirty_mask[i,j,0]=True
    p.grid.revision+=1
    assert not p._gate(np.zeros(3),np.array([0.,.03]))


def test_reverse_requires_explicit_short_stage2_path(policy):
    assert not policy._gate(np.zeros(3),np.array([-.03,0.]))


def test_current_controller_has_no_legacy_observation_chain(policy):
    names={c.__name__ for c in type(policy).__mro__}
    assert not names.intersection({'OperablePolicy','ViewRefreshPolicy','RangeAwarePolicy','EdgeRecoveryPolicy'})
    assert not hasattr(policy,'center_recoveries') and not hasattr(policy,'observation_moves')
    assert not hasattr(policy,'_combined_clipped_view_move')
    assert all(k not in PROFILE for k in RETIRED_PROFILE)
    assert all(k not in SETTINGS for k in RETIRED_SETTINGS)


def test_existing_numeric_limits_are_unchanged():
    assert PROFILE==dict((k,REVISION if k=='revision' else v) for k,v in OLD_PROFILE.items() if k not in RETIRED_PROFILE)
    assert SETTINGS=={k:v for k,v in OLD_SETTINGS.items() if k not in RETIRED_SETTINGS}


@pytest.mark.parametrize('kind',['valid','uncertified','long_route','old_revision'])
def test_receiver_requires_registered_bounded_certified_reverse(config,kind):
    from test_v4_view_refresh import packet
    p=packet(method_revision=REVISION,policy_revision=REVISION)
    if kind=='uncertified':p['all_early_brakes_certified']=False
    if kind=='long_route':p['v4']['stage2_reverse']['path_length_m']=1.
    if kind=='old_revision':p['policy_revision']='rgbd-v4-target-centered-dev-v20'
    assert V4Receiver(config,'test').offer(p,1.)==(kind=='valid')


def test_native_factory_selects_current_controller(config):
    import rgbd_v4.unified_policy as module
    path=Path(module.__file__).parents[1]/'scripts/run_femto_nav3d_native.py'
    tree=ast.parse(path.read_text())
    setup=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Call) and
        ast.unparse(n.test)=="config['development']['stage2_navigation'].get('v4', {}).get('enabled')")
    namespace=dict(config=config)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[setup],type_ignores=[])),str(path),'exec'),namespace)
    assert namespace['FemtoPolicy'] is UnifiedWorkareaPolicy and namespace['FemtoReceiver'] is V4Receiver
