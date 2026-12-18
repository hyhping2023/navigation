"""Plan inside the unchanged arrival window instead of forcing its exact centre."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.precision_entry import PrecisionEntry
from rgbd_v2.staged_approach import configure
from rgbdnav.planning import advance
from test_depth_v2_precision_entry import fixture as base_fixture

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v18.json'

def fixture():
 old,p,frame,queries=base_fixture();c=load_nav3d(PROFILE);s=c['development']['stage2_navigation']['depth_v2']['staged_approach']
 e=PrecisionEntry(s['precision_entry'],s['precision_arrival_region']);p.staged_approach.precision_entry=e
 p.close.update(longitudinal_tolerance_m=.025,yaw_tolerance_rad=.012)
 p.checker.certify_native_lease=lambda *a:True
 return e,p,frame,queries


def test_actual_failure_pattern_nominal_endpoint_blocked_but_original_arrival_region_has_a_full_connection():
 e,p,f,qs=fixture();goal=np.array([.28,0.,0.]);pose=np.array([0.,-.19,0.]);original=goal.copy();close=deepcopy(p.close)
 def motion(start,vw,t,**kw):return advance(start,vw,t)[0]<=.274
 p.checker.motion=motion
 v=e.command(p,f,pose,goal,True)
 assert v.any() and e.last['geometry_suffix_valid'] and e.last['arrival_region_endpoint_native_valid']
 end=np.array(e.last['planned_arrival_region_se2'])
 assert np.allclose(end,[.2675,0.,0.]) and abs(goal[0]-end[0])<p.close['longitudinal_tolerance_m']
 assert e.last['arrival_region_offset_m']==.0125 and np.array_equal(goal,original) and p.close==close
 legacy=PrecisionEntry(e.settings);assert not legacy.command(p,f,pose,goal,True).any()
 assert not legacy.last['geometry_suffix_valid']


def test_arrival_offset_comes_from_the_existing_current_task_tolerance():
 e,p,f,qs=fixture();p.close['longitudinal_tolerance_m']=.008
 assert e.command(p,f,np.array([0.,-.19,0.]),np.array([.28,0.,0.]),True).any()
 assert e.last['arrival_region_offset_m']==pytest.approx(.004)
 assert e.last['planned_arrival_region_se2'][0]==pytest.approx(.276)


def test_a_stopped_native_endpoint_certificate_is_required_in_addition_to_the_geometric_line():
 e,p,f,qs=fixture();p.checker.certify_native_lease=lambda *a:False
 assert not e.command(p,f,np.array([0.,-.19,0.]),np.array([.28,0.,0.]),True).any()
 assert not e.last['arrival_region_endpoint_native_valid'] and 'not_clear' in p.status

@pytest.mark.parametrize('kind',['current_native','unknown','obstacle'])
def test_original_current_motion_and_map_vetoes_are_never_bypassed(kind):
 e,p,f,qs=fixture()
 if kind=='current_native':p._gate=lambda *a:False
 else:p.checker.motion=lambda *a,**k:False
 assert not e.command(p,f,np.array([0.,-.19,0.]),np.array([.28,0.,0.]),True).any()


def test_within_original_window_a_forward_only_alignment_does_not_request_reverse():
 e,p,f,qs=fixture();e.commit=1;e.phase='align';e.checkpoint_identity_requested=False
 v=e.command(p,f,np.array([.285,0.,.2]),np.array([.28,0.,0.]),True)
 assert v[0]==0 and v[1]<0 and all(q[1][0]>=0 for q in qs)
 assert e.last['geometry_suffix_valid'] and e.last['planned_arrival_region_se2'][0]==pytest.approx(.285)


def test_outside_original_longitudinal_window_does_not_claim_a_new_arrival_region():
 e,p,f,qs=fixture();e.commit=1;e.phase='align';e.checkpoint_identity_requested=False
 assert not e.command(p,f,np.array([.311,0.,.2]),np.array([.28,0.,0.]),True).any()
 assert not e.last['geometry_suffix_valid'] and e.last['planned_arrival_region_se2'] is None


def test_outside_original_lateral_window_never_certifies_a_stopped_arrival_pose():
 e,p,f,qs=fixture();e.commit=1;e.phase='align';e.checkpoint_identity_requested=False
 assert not e.command(p,f,np.array([.2,-.03,.1]),np.array([.28,0.,0.]),True).any()
 assert not e.last['geometry_suffix_valid']


def test_profile_only_enables_the_original_arrival_region_and_keeps_all_old_parameters():
 new=json.loads(PROFILE.read_text());old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v17.json').read_text())
 new.pop('revision');old.pop('revision');new['depth_v2']['staged_approach'].pop('precision_arrival_region');assert new==old

@pytest.mark.parametrize('key,value',[('longitudinal_fraction',1.5),('uses_original_tolerances',False),('requires_stopped_native_endpoint',False),('writes_free_map',True),('motion_authority',True),('categories',['fridge'])])
def test_arrival_region_contract_cannot_relax_scoring_geometry_or_motion_authority(key,value):
 c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['precision_arrival_region'][key]=value
 with pytest.raises(ValueError):configure(c)


def test_v18_keeps_only_the_same_three_predeclared_single_case_trials():
 from test_depth_v2_single_case_stability import inputs,runner
 d=inputs();d['settings']=json.loads(PROFILE.read_text());d['authorization']['candidate']=d['settings']['revision'];runner.validate_functional_scope(**d)
 d['scope']=runner.SYNC_SINK_SCOPE;d['authorization']['scope']=d['scope'];d['names']=list(runner.SYNC_SINK_CASES);d['authorization']['cases']=d['names']
 with pytest.raises(ValueError):runner.validate_functional_scope(**d)
