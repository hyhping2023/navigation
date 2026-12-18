"""Isolated candidate checks; active/frozen r14 is not imported or modified."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
def candidate(name):
    spec=importlib.util.spec_from_file_location('femto_dev.'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    # Resource lookup only: candidate implementation stays in this directory.
    module.__file__=str(ROOT/'depth_method/femto_dev'/f'{name}.py')
    return module
views=candidate('stage2_views3d')
nav=candidate('stage2_nav3d')
Nav3DPolicy,ObservationPlanner=nav.Nav3DPolicy,views.ObservationPlanner
from femto_dev.stage2_evidence import PersistentEvidenceMap,DepthSource
from femto_dev.stage2_body import LayeredBodyChecker
def config():
    c=nav.load_nav3d();c['mapping']['extent_m']=4.;return c
def free_world():
    g=PersistentEvidenceMap(config());g.time=0.;g.free_at[:]=0.;g.current_pose=np.array([-1.5,-1.5,0.]);g.revision+=1
    return g,LayeredBodyChecker(g)

# The functions below can also be appended to the normal runtime regressions
# after the candidate has been selected and its active source frozen.
def pending_endpoint_policy(monkeypatch,old_empty=False,route=None):
    p=Nav3DPolicy(config(),'board');p.grid.time=1.;p.goal_assessment=dict(status='pending_depth_evidence',
        missing_volume=dict(missing_xyz=[[.75,0.,.075],[.80,0.,.075]],missing_xyz_count=2))
    p.blocker=route
    if old_empty:p.require_lateral_baseline=True;p.unproductive_probes=np.empty((0,3))
    captured=[]
    def select(checker,pose,probes,*args,**kwargs):
        captured.append(np.asarray(probes).copy());p.observation_planner.last_search=dict(reason='test_stop');return None
    monkeypatch.setattr(p.observation_planner,'select',select)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    return p,captured

def test_docking_missing_volume_is_used_without_route_blocker(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch);before=p.grid.free_at.copy()
    assert not p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'route_evidence_boundary').any()
    assert np.array_equal(captured[0],[[.75,0.,.075],[.80,0.,.075]])
    assert p.blocker['observation_volume_source']=='actual_docking_endpoint_query'
    assert np.array_equal(before,p.grid.free_at) and not p.grid.occupied.any()

def test_empty_previous_observation_cannot_hide_new_endpoint_missing_volume(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch,old_empty=True)
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'measured_view_requires_lateral_baseline')
    assert len(captured[0])==2 and (captured[0][:,2]==.075).all()

def test_route_and_endpoint_unknown_volume_both_reach_observation_ranking(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch,route=dict(missing_xyz=[[.5,.1,1.]],missing_xyz_count=1))
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'local_body_sweep_blocked')
    assert len(captured[0])==3 and {tuple(q) for q in captured[0]}=={(.5,.1,1.),(.75,0.,.075),(.80,0.,.075)}

def test_observation_endpoint_inputs_still_filter_measured_free_and_obstacles(monkeypatch):
    p,captured=pending_endpoint_policy(monkeypatch)
    a,b=np.asarray(p.goal_assessment['missing_volume']['missing_xyz'])
    ij=p.grid.cells(a[:2]);z=int((a[2]-p.grid.p['z_min_m'])/p.grid.z_resolution)
    p.grid.occupied[*ij,z]=True
    ij=p.grid.cells(b[:2]);p.grid.free_at[*ij,z]=1.;p.grid.revision+=1
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,None,'endpoint_unknown')
    assert captured[0].size==0 and p.grid.occupied.any()

def setup_fair_view_search(monkeypatch):
    g,checker=free_world();s=g.config['development']['stage2_navigation']['views']
    s.update(fair_search_across_stopped_frames=True,maximum_path_checks=1,soft_search_budget_s=30.,
        preturn_angles_rad=[],translation_durations_s=[],angles_rad=[.24,-.24],context_gain_weight=0.,measured_return_support=False)
    monkeypatch.setattr(views,'potential_visibility',lambda grid,q,points:np.ones(len(points),bool))
    return g,checker,ObservationPlanner(g.config)

def test_short_search_budget_checks_a_different_hypothesis_on_next_stopped_frame(monkeypatch):
    g,checker,planner=setup_fair_view_search(monkeypatch);calls=[]
    def motion(pose,command,duration):calls.append(command[1]);return command[1]<0
    monkeypatch.setattr(checker,'motion',motion)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True) is None
    assert calls==[.25]
    # New frame/revision never reuses failed or successful motion authority.
    g.revision+=1
    result=planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True)
    assert result is not None and result['commands'][0]['vw'][1]<0 and calls[-1]<0
    assert planner.last_search['fair_search_order_only']

def test_search_order_memory_never_reuses_a_previous_motion_or_lease_certificate(monkeypatch):
    g,checker,planner=setup_fair_view_search(monkeypatch);calls=[]
    monkeypatch.setattr(checker,'motion',lambda *a:calls.append(a) or True)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:True) is not None
    g.revision+=1;before=len(calls)
    assert planner.select(checker,np.zeros(3),[[.5,0.,1.]],[],lambda *a:False) is None
    assert len(calls)>before and planner.last_search['lease_rejections']>0

def test_corridor_heading_coverage_rotates_after_a_soft_budget_cutoff(monkeypatch):
    p=Nav3DPolicy(config(),'board');s=p.settings['exploration_corridors']
    s.update(angles_rad=[0.,.5,1.,-.5],maximum_distance_m=.4,soft_search_budget_s=1.5,fair_heading_search=True)
    monkeypatch.setattr(p.checker,'motion',lambda *a:True);monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    clock=iter(np.arange(0.,100.,.5));monkeypatch.setattr(nav.time,'monotonic',lambda:next(clock))
    p._certified_exploration_goal(np.zeros(3));first=[r['turn_rad'] for r in p.exploration_corridors]
    p.exploration_departure=None;p._certified_exploration_goal(np.zeros(3));second=[r['turn_rad'] for r in p.exploration_corridors]
    assert first==[0.,.5,1.] and -.5 in second

def test_exploration_penalizes_returning_to_a_previously_measured_position(monkeypatch):
    p=Nav3DPolicy(config(),'board');s=p.settings['exploration_corridors']
    s.update(angles_rad=[0.,np.pi/2],maximum_distance_m=.4,soft_search_budget_s=30.,
        visited_position_penalty_m=.3,visited_position_radius_m=.25)
    p.grid.sources=[DepthSource(0.,0,0,np.array([.34,0.,0.]),np.zeros((1,1),np.float32))]
    monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:pose)
    monkeypatch.setattr(p.checker,'motion',lambda *a:True);monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    goal=p._certified_exploration_goal(np.zeros(3))
    assert goal[1]>.3 and abs(goal[0])<1e-8
    assert p.exploration_corridors[0]['revisit_penalty_m']>0
