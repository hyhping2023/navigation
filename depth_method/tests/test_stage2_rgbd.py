from types import SimpleNamespace
import numpy as np
from femto_dev.full36 import load_full36
from femto_dev.stage2_rgbd import Stage2Policy, load_stage2
from femto_dev.stage2_targets import finite_surface
from femto_dev.stage2_routes import grid_route


def policy():
    config=load_stage2();config['mapping']['extent_m']=4.
    p=Stage2Policy(config,'board');p.grid.time=0.;p.current_applied=np.zeros(2)
    return p


def target_at(p,goal=(1.,0.,0.)):
    n=np.array([-1.,0.]);distance=.2775+.12
    surface=np.array([goal[0]+distance,goal[1],.82])
    p.target.fix=dict(center=surface+[.15,0,.05],surface=surface,normal=n,
                      sequence=0,time_s=0.,finite_surface_validated=True)
    p.target.complete_anchor=True


def plane_points(height_low,height_high,y_low=-.4,y_high=.4):
    y,z=np.meshgrid(np.linspace(y_low,y_high,35),np.linspace(height_low,height_high,25))
    return np.column_stack((np.ones(y.size),y.ravel(),z.ravel()))


def test_surface_uses_operating_edge_not_low_support_brace():
    c=load_stage2();s=c['development']['stage2_navigation'];center=np.array([1.15,0.,.87])
    assert finite_surface(plane_points(.20,.40),center,np.zeros(3),'board',c['docking'],s) is None
    good=finite_surface(plane_points(.67,.83),center,np.zeros(3),'board',c['docking'],s)
    assert good is not None and good['finite_surface_validated']
    assert abs(good['surface'][0]-1)<1e-6


def test_surface_projection_cannot_extend_beyond_observed_edge():
    c=load_stage2();s=c['development']['stage2_navigation']
    assert finite_surface(plane_points(.67,.83),np.array([1.15,.50,.87]),np.zeros(3),'board',c['docking'],s) is None


def test_support_on_wrong_side_of_target_is_rejected():
    c=load_stage2();s=c['development']['stage2_navigation']
    assert finite_surface(plane_points(.67,.83),np.array([.8,0.,.87]),np.zeros(3),'board',c['docking'],s) is None


def test_endpoint_centre_free_does_not_override_body_collision():
    p=policy();target_at(p);p.grid.free_at[:]=0.
    cell=p.grid.cells(np.array([1.2,.05]));zi=np.argmin(abs(p.grid.z-.15))
    p.grid.occupied[cell[0],cell[1],zi]=True
    center=p.grid.cells(np.array([1.,0.]))
    assert not p.grid.occupied[center[0],center[1]].any()
    assert p.assess_goal()['status']=='rejected_obstacle'


def test_unknown_endpoint_remains_pending_and_cannot_handover():
    p=policy();target_at(p);p.stage=2
    assert p.assess_goal()['status']=='pending_depth_evidence'
    p._travel(SimpleNamespace(time_s=0.),np.array([.98,0,0]),True)
    assert p.stage==2 and not p.terminal
    assert not np.isfinite(p.grid.free_at).any()


def test_measured_free_endpoint_can_be_accepted():
    p=policy();target_at(p);p.grid.free_at[:]=0.
    assert p.assess_goal()['status']=='certified_endpoint'


def test_known_grid_route_detours_without_unknown_or_diagonal_corner_cutting():
    p=policy();p.grid.free_at[:]=0.;g=p.grid
    wall=g.cells(np.array([.3,0.]))[0]
    # A finite wall ending near y=.4 requires a detour.
    low=g.cells(np.array([0.,-.5]))[1];high=g.cells(np.array([0.,.4]))[1]
    g.occupied[wall,low:high+1,:]=True
    route=grid_route(g,None,np.zeros(3),np.array([.8,0,0]))
    assert route['complete'] and len(route['path'])>2
    points=np.array(route['path']);cells=g.cells(points)
    assert not g.occupied[cells[:,0],cells[:,1]].any()
    assert max(abs(points[:,1]))>.4


def test_unknown_columns_do_not_become_route_cells():
    p=policy();g=p.grid
    route=grid_route(g,None,np.zeros(3),np.array([1.,0,0]))
    assert not route['complete'] and len(route['path'])==1
    assert not np.isfinite(g.free_at).any()


def test_blocked_approach_enters_recovery_instead_of_repeating_zero(monkeypatch):
    import femto_dev.stage2_rgbd as module
    p=policy();p.stage=2;calls=[]
    monkeypatch.setattr(p,'corridor_goals',lambda pose:[(1.,np.array([1.,0,0]))])
    monkeypatch.setattr(module,'grid_route',lambda *args:dict(path=[[0.,0.],[.3,0.]],complete=False,expansions=1))
    monkeypatch.setattr(p,'_local_route_command',lambda *args:(None,False))
    monkeypatch.setattr(p,'_begin_view',lambda *args:calls.append(args[-1]) or np.array([0.,.2]))
    command=p._travel(SimpleNamespace(time_s=0.),np.zeros(3),True)
    assert calls==['local_route_not_certified'] and command[1]>.0


def test_active_view_is_rechecked_and_stops_when_map_changes(monkeypatch):
    p=policy();p.view=dict(mode='turn',yaw=.5,started=0.)
    monkeypatch.setattr(p,'_gate',lambda *args:False)
    command=p._execute_view(SimpleNamespace(time_s=.1),np.zeros(3),True)
    assert not command.any() and p.view is None


def test_visibility_predictions_never_write_free_evidence():
    p=policy();before=p.grid.free_at.copy();points=p._view_probes(np.zeros(3),np.array([1.,0,0]))
    assert p._view_gain(np.zeros(3),points,None)>0
    assert np.array_equal(before,p.grid.free_at,equal_nan=True)


def test_recovery_has_bounded_budget_and_no_reverse_authority():
    p=policy();p.view_count=p.settings['max_observation_views']
    assert not p._begin_view(SimpleNamespace(time_s=0.),np.zeros(3),True,None,'test').any()
    assert p.stage2_failure=='stage2_observation_budget_exhausted'
    assert not p._gate(np.zeros(3),[-.01,0])


def test_stage1_prior_and_stage3_target_tolerances_are_preserved():
    old=load_full36();new=load_stage2()
    assert old['development']['startup']==new['development']['startup']
    assert old['development']['three_stage']==new['development']['three_stage']
    assert old['development']['close_approach']==new['development']['close_approach']
    assert old['robot']==new['robot'] and old['camera']==new['camera']


def test_continuous_switch_preserves_original_prior_and_map():
    p=policy();p.checker.anchor=np.array([.1,.2,0]);p.start_prior_anchor=p.checker.anchor.copy()
    p.terminal=True;p.status='arrived_rgbd_confirmed';grid=p.grid
    p.set_goal('sink')
    assert np.array_equal(p.checker.anchor,[.1,.2,0]) and p.grid is grid and p.stage==2
    assert type(p.target).__name__=='FiniteSurfaceTracker' and p.view is None
