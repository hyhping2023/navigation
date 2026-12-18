"""A clear parked body can still be unable to turn out of an inset target plane."""
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_docking3d import DockingCandidates
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
from rgbd_v2.policy import DepthV2Policy
from rgbd_v2.staged_approach import configure
PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v7.json'

def fixture(unknown=False):
 c=load_nav3d(PROFILE);c['mapping']['extent_m']=4.;g=FullHeightMap(c);g.time=1.
 if not unknown:g.free_at[:]=1.
 ij=g.cells(np.column_stack((np.full(61,1.5),np.linspace(-1.5,1.5,61))))
 g.occupied[ij[:,0],ij[:,1],0]=True;g.hit_z[ij[:,0],ij[:,1]]=.8;g.revision+=1
 checker=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2'])
 front=max(b['center'][0]+b['size'][0]/2 for b in c['robot']['collision_boxes_base'])
 f=dict(surface=np.array([1.58,0.,.8]),normal=np.array([-1.,0.]),finite_edge_tangent_interval_m=[-.4,.4],
     finite_surface_validated=True,time_s=1.,sequence=10)
 tracker=SimpleNamespace(fix=f,minimum_standoff_m=.12,selected_parameters=None,
     departure_turn_settings=c['development']['stage2_navigation']['depth_v2']['staged_approach']['source_departure']['turn_reserve'],
     current_support=SimpleNamespace(planning_geometry=lambda f:None),
     candidate_pose=lambda distance,offset:np.array([1.58-front-distance,-offset,0.]))
 return c,g,checker,tracker

def test_adaptive_source_prefers_nearest_centered_pose_with_certified_turn():
 c,g,checker,t=fixture();candidate=DockingCandidates(c)
 q=t.candidate_pose(.17,0.)
 assert checker.assess(q)['valid']
 assert DockingCandidates.departure_turn(checker,q,t.departure_turn_settings) is None
 before=g.occupied.copy();free=g.free_at.copy()
 assessment,goal=candidate.assess(t,checker,np.zeros(3))
 assert assessment['status']=='certified_endpoint' and assessment['standoff_m']>.17
 assert assessment['tangent_offset_m']==0. and assessment['departure_turn_direction'] in (-1,1)
 assert len(candidate.last)<=15 and len(candidate.last)<len(t.departure_turn_settings['standoffs_m'])
 assert not assessment['departure_motion_authorized'] and assessment['departure_turn_map_revision']==g.revision
 assert np.array_equal(g.occupied,before) and np.array_equal(g.free_at,free)
 assert checker.motion(goal,[0,.2*assessment['departure_turn_direction']],math.pi/2/.2)

def test_unknown_space_cannot_be_used_to_manufacture_a_departure_turn():
 c,g,checker,t=fixture(True);candidate=DockingCandidates(c)
 a,q=candidate.assess(t,checker,np.zeros(3))
 assert a['status']!='certified_endpoint' and len(candidate.last)<=15
 assert not np.isfinite(g.free_at).any()

def test_final_task_keeps_original_candidates_without_the_followup_intent():
 c,g,checker,t=fixture();t.departure_turn_settings=None;t.minimum_standoff_m=None
 candidate=DockingCandidates(c);candidate.assess(t,checker,np.zeros(3))
 assert len(candidate.last)==15 and {a['standoff_m'] for a in candidate.last}=={.12,.145,.17}
 assert all('departure_turn_direction' not in a for a in candidate.last)

def test_midpoint_rejection_skips_full_sweep_and_does_not_issue_a_command():
 c,g,checker,t=fixture();calls=[]
 x=SimpleNamespace(assess=lambda q:dict(valid=False),motion=lambda *args:calls.append(args) or True)
 assert DockingCandidates.departure_turn(x,np.zeros(3),t.departure_turn_settings) is None
 assert calls==[]

def test_body_clear_without_turn_has_an_explicit_pending_status():
 c,g,checker,t=fixture();candidate=DockingCandidates(c)
 # A real obstacle map whose safe source set is bounded away from the closest points.
 t.departure_turn_settings=dict(t.departure_turn_settings,standoffs_m=[.17])
 a,q=candidate.assess(t,checker,np.zeros(3))
 assert a['status']=='pending_departure_turn_space' and a['body_endpoint_clear']
 assert a['departure_turn_direction'] is None and not a['departure_motion_authorized']
 assert a['departure_turn_failure']['occupied_xyz_count']>0

def test_followup_switch_removes_adaptive_candidates_and_keeps_no_reverse_contract():
 c=load_nav3d(PROFILE);p=DepthV2Policy(c,'sink');p.set_followup_goal('fridge')
 assert p.target.departure_turn_settings['angle_rad']==math.pi/2
 assert p.target.minimum_standoff_m==.12 and p.close['longitudinal_tolerance_m']==.008
 p.terminal=True;p.status='arrived_rgbd_confirmed';p.set_goal('fridge')
 assert p.target.departure_turn_settings is None and p.target.minimum_standoff_m is None
 assert p.close==c['development']['close_approach']

@pytest.mark.parametrize('key,value',[('motion_authority',True),('maximum_candidates',30),('rate_rad_s',.4),
    ('angle_rad',math.pi),('standoffs_m',[.12,.4])])
def test_departure_proposal_contract_is_bounded(key,value):
 c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['source_departure']['turn_reserve'][key]=value
 with pytest.raises(ValueError):configure(c)
