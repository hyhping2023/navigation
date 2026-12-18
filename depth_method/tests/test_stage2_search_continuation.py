"""Search continuity is a suggestion; refreshed maps still own motion authority."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_lattice import BodyLatticePlanner,route_waypoint
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from test_stage2_nav3d import rotation_view_policy


class Clock:
    def __init__(self):self.value=0.
    def now(self):return self.value


class Checker:
    def __init__(self,clock):
        self.clock=clock;self.anchor=np.zeros(3);self.blocked=False
        self.grid=SimpleNamespace(revision=1,geometry_epoch=0,time=0.,pose_budget=0.,current_pose=np.zeros(3))
    def motion(self,pose,command,duration,details=False):
        self.clock.value+=.25
        report=dict(reason='measured_obstacle' if self.blocked else '3d_body_sweep_certified',
            missing_xyz=np.empty((0,3)),occupied_xyz=np.array([[0.,0.,.5]]) if self.blocked else np.empty((0,3)))
        return (not self.blocked,report) if details else not self.blocked
    def diagnostic(self,report):return dict(reason=report['reason'])


def search(monkeypatch):
    clock=Clock();monkeypatch.setattr('femto_dev.stage2_lattice.time.monotonic',clock.now)
    c=load_nav3d();p=c['development']['stage2_navigation']['search'];p['soft_wall_budget_s']=1.
    return BodyLatticePlanner(c),Checker(clock)


def refresh(checker):
    checker.grid.revision+=1;checker.grid.time+=.1


def test_map_refresh_continues_search_but_never_relabels_old_edges_as_current(monkeypatch):
    planner,checker=search(monkeypatch);goal=np.array([.9,0.,0.]);rows=[]
    for _ in range(20):
        rows.append(planner.route(checker,np.zeros(3),goal,require_yaw=False));refresh(checker)
        if rows[-1]['hypothetical_goal_reached']:break
    assert len(rows)>2 and rows[-1]['expansions']>rows[0]['expansions']
    assert rows[-1]['hypothetical_goal_reached'] and rows[-1]['resumed_proposal_tree']
    assert rows[-1]['proposal_only'] and not rows[-1]['complete'] and not rows[-1]['full_body_3d_checked']
    assert rows[-1]['map_revision']==1 and rows[-1]['planning_reference_time_s']==0.
    assert not rows[-1]['current_start_connector_certified']


def test_exact_snapshot_search_keeps_its_original_completion_contract(monkeypatch):
    planner,checker=search(monkeypatch);goal=np.array([.45,0.,0.])
    for _ in range(20):
        route=planner.route(checker,np.zeros(3),goal,require_yaw=False)
        if route['complete']:break
    assert route['complete'] and route['resumed_same_snapshot'] and not route['proposal_only']


def test_an_identical_followup_cannot_promote_a_previously_uncertified_proposal(monkeypatch):
    planner,checker=search(monkeypatch);goal=np.array([.9,0.,0.])
    planner.route(checker,np.zeros(3),goal,require_yaw=False);refresh(checker)
    planner.route(checker,np.zeros(3),goal,require_yaw=False)
    route=planner.route(checker,np.zeros(3),goal,require_yaw=False)
    assert route['resumed_same_snapshot'] and route['proposal_only']
    assert not route['complete'] and not route['full_body_3d_checked']


def test_docking_yaw_connector_does_not_reuse_cross_snapshot_proposals(monkeypatch):
    planner,checker=search(monkeypatch);goal=np.array([.9,0.,0.])
    planner.route(checker,np.zeros(3),goal);refresh(checker)
    route=planner.route(checker,np.zeros(3),goal)
    assert route['expansions']==1 and not route['resumed_proposal_tree'] and not route['proposal_only']


def test_coordinate_correction_and_large_start_displacement_discard_the_tree(monkeypatch):
    planner,checker=search(monkeypatch);goal=np.array([.9,0.,0.])
    planner.route(checker,np.zeros(3),goal,require_yaw=False);refresh(checker);checker.grid.geometry_epoch+=1
    route=planner.route(checker,np.zeros(3),goal,require_yaw=False)
    assert route['expansions']==1 and not route['resumed_proposal_tree']
    refresh(checker);moved=np.array([.051,0.,0.]);checker.grid.current_pose=moved
    route=planner.route(checker,moved,goal,require_yaw=False)
    assert route['expansions']==1 and not route['resumed_proposal_tree']


def test_current_first_motion_view_filter_is_used_before_creating_a_root_edge(monkeypatch):
    planner,checker=search(monkeypatch)
    planner.start_motion_predicate=lambda q,vw,d:vw[0]==0 and vw[1]>0
    route=planner.route(checker,np.zeros(3),np.array([.9,0.,0.]),require_yaw=False)
    root_children=[node for node in planner.session['nodes'] if node[1]==0]
    assert route['search_pending'] and len(root_children)==1
    assert np.array_equal(root_children[0][2],[0.,.3])


def test_an_old_proposal_cannot_bypass_a_current_motion_rejection(monkeypatch):
    planner,checker=search(monkeypatch);goal=np.array([.9,0.,0.])
    planner.route(checker,np.zeros(3),goal,require_yaw=False);refresh(checker)
    route=planner.route(checker,np.zeros(3),goal,require_yaw=False)
    p=rotation_view_policy();p.route=route;p.body_planner.session=object();calls=[]
    monkeypatch.setattr(p,'_gate',lambda q,cmd,duration=.4:calls.append(cmd.copy()) or False)
    assert p._proposal_route_command(np.zeros(3),route_waypoint(route,np.zeros(3))) is None
    assert calls and p.route['proposal_invalidated'] and p.body_planner.session is None


def test_proposal_retention_ends_at_its_waypoint_or_on_a_coordinate_change():
    p=rotation_view_policy();p.settings['search']['resume_proposals_across_map_updates']=True
    p.route=dict(proposal_only=True,geometry_epoch=p.grid.geometry_epoch,requires_goal_yaw=False,
        path=[[0.,0.,0.],[.09,0.,.225]],commands=[[.12,.3]])
    p.route_goal=np.array([.9,0.,0.]);assert p._retain_proposal_route(np.zeros(3),p.route_goal,False)
    assert not p._retain_proposal_route(np.array([.09,0.,.225]),p.route_goal,False)
    p.grid.geometry_epoch+=1;assert not p._retain_proposal_route(np.zeros(3),p.route_goal,False)


def test_a_positional_proposal_waypoint_does_not_impose_an_unrequested_final_yaw():
    p=rotation_view_policy();p.settings['search']['resume_proposals_across_map_updates']=True
    p.route=dict(proposal_only=True,geometry_epoch=p.grid.geometry_epoch,requires_goal_yaw=False,
        path=[[0.,0.,0.],[.09,0.,.225]],commands=[[.12,.3]])
    p.route_goal=np.array([.9,0.,0.])
    assert not p._retain_proposal_route(np.array([.09,0.,-.2]),p.route_goal,False)


def test_a_reached_proposal_waypoint_replans_before_the_normal_timer(monkeypatch):
    c=load_nav3d();c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    goal=np.array([.9,0.,0.]);pose=np.array([.09,0.,-.2]);p.exploration_departure=dict(heading_prepared=True)
    p.route=dict(proposal_only=True,geometry_epoch=p.grid.geometry_epoch,requires_goal_yaw=False,complete=False,
        path=[[0.,0.,0.],[.09,0.,.225]],commands=[[.12,.3]])
    p.route_goal=goal.copy();p.route_time=1.
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a:None)
    monkeypatch.setattr(p,'_certified_exploration_goal',lambda *a:goal)
    calls=[]
    def new_route(*args,**kwargs):
        calls.append(True)
        return dict(path=[pose.tolist()],commands=[],complete=False,progress_m=0.,map_revision=p.grid.revision,
            geometry_epoch=p.grid.geometry_epoch,requires_goal_yaw=False,search_pending=True,
            exit_reason='soft_wall_budget_exhausted',blocker=None)
    monkeypatch.setattr(p.body_planner,'route',new_route)
    assert not p._travel(SimpleNamespace(time_s=1.01,sequence=10),pose,True).any() and calls


def test_pending_search_collects_current_depth_instead_of_premature_observation(monkeypatch):
    c=load_nav3d();c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    goal=np.array([.9,0.,0.]);p.exploration_departure=dict(heading_prepared=True)
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a:None)
    monkeypatch.setattr(p,'_certified_exploration_goal',lambda *a:goal)
    route=dict(path=[[0.,0.,0.]],commands=[],complete=False,progress_m=0.,map_revision=p.grid.revision,
        geometry_epoch=p.grid.geometry_epoch,requires_goal_yaw=False,search_pending=True,
        exit_reason='soft_wall_budget_exhausted',blocker=dict(missing_xyz=[[.4,0.,1.]]))
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:route.copy())
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Search frontier was abandoned')))
    monkeypatch.setattr(p,'_certified_incremental_prefix',lambda *a:(_ for _ in ()).throw(AssertionError('Blind prefix preempted pending search')))
    assert not p._travel(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True).any()
    assert p.status=='nav3d_search_continues_with_new_depth'
