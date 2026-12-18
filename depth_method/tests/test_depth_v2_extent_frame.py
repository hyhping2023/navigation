"""An unchanged basin measurement must not move when a newer outer normal varies."""
from pathlib import Path
from types import SimpleNamespace as NS
from copy import deepcopy
import json,math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_target_extent import CurrentTargetExtent
from femto_dev.stage2_slam import compose,move_points
from rgbd_v2.staged_approach import configure

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v17.json'

def fixture(version='v17'):
 c=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_recovery_'+version+'.json'))
 slam=NS(source_pose=lambda anchor,pose:pose)
 e=CurrentTargetExtent(c,None,slam);e.source=dict(center=np.array([.6,.02,0.]),baseline=np.array([1.,0.,0.]),
    normal=np.array([-1.,0.]),anchor_id=0,source_pose=np.zeros(3),time_s=2.,sequence=20,pose_budget=.01,
    observed_width_m=.6,confirmation_sources=[dict(sequence=q,time_s=q*.1) for q in [16,18,20]],
    semantic_geometry_sequence=9,support_sequence=19)
 return c,e,dict(center=np.array([1.,0.,0.]))


def test_original_source_is_stable_despite_a_permitted_new_outer_normal_change():
 _,e,fix=fixture();before=deepcopy(e.source);old=e.planning_center(fix,3.,.01,np.array([-1.,0.]))
 current=np.array([-math.cos(.079),-math.sin(.079)])
 found=e.planning_center(fix,3.,.01,current)
 assert np.allclose(found['center'],old['center']) and found['center_projection_uses_source_normal']
 assert found['center_projection_normal_source_sequence']==20 and np.allclose(found['center_projection_normal_xy'],[-1,0])
 assert found['time_s']==2. and found['sequence']==20 and found['observation_age_s']==1.
 for k in before:
  if isinstance(before[k],np.ndarray):assert np.array_equal(before[k],e.source[k])
  else:assert before[k]==e.source[k]
 assert not found['free_space_authority'] and not found['semantic_confirmation_refreshed']


def test_legacy_projection_reproduces_the_false_shift_but_stays_unchanged_when_flag_absent():
 _,old,fix=fixture('v16');_,new,_=fixture();current=np.array([-math.cos(.079),-math.sin(.079)])
 initial=old.planning_center(fix,3.,.01,np.array([-1.,0.]))
 shifted=old.planning_center(fix,3.,.01,current);corrected=new.planning_center(fix,3.,.01,current)
 assert np.linalg.norm(np.array(shifted['center'])-initial['center'])>.025
 assert np.allclose(corrected['center'],initial['center'])
 assert 'center_projection_uses_source_normal' not in shifted


def test_slam_rotates_source_point_and_source_normal_together():
 _,e,fix=fixture();d=np.array([.1,-.2,.13]);e.slam.source_pose=lambda anchor,pose:compose(d,pose)
 fix['center']=move_points(fix['center'][None,:],d)[0]
 a=.13+.079;found=e.planning_center(fix,3.,.01,np.array([-math.cos(a),-math.sin(a)]))
 expected=move_points(np.array([[1.,.02,0.]]),d)[0]
 assert np.allclose(found['center'],expected) and np.allclose(found['center_projection_normal_xy'],[-math.cos(.13),-math.sin(.13)])

@pytest.mark.parametrize('kind',['expired','budget','negative_budget','baseline_changed'])
def test_frame_correction_keeps_original_source_age_pose_budget_and_identity_geometry_bounds(kind):
 _,e,fix=fixture();now=3.;budget=.01
 if kind=='expired':now=47.001
 elif kind=='budget':budget=.0351
 elif kind=='negative_budget':budget=-.001
 else:fix['center'][0]+=.31
 assert e.planning_center(fix,now,budget,np.array([-1.,0.])) is None


def test_genuine_new_tangential_measurement_still_exceeds_the_original_center_limit():
 from test_depth_v2_precision_reference import fixture as reference_fixture
 c,t,o,e,ref,checker,goal,a=reference_fixture();new=load_nav3d(PROFILE)
 t.config=new;o.config=new;e.config=new
 e.source['center'][1]=.02  # Exercise a real shift below the unchanged 10cm correction cap.
 assert ref.commit(t,np.zeros(3),goal,a)
 e.source['center'][1]+=.05
 assert ref.assess(t,checker) is None and ref.last['status']=='precision_reference_center_changed'


def test_bounded_current_normal_noise_does_not_replace_the_original_center_reference():
 from test_depth_v2_precision_reference import fixture as reference_fixture
 c,t,o,e,ref,checker,goal,a=reference_fixture();new=load_nav3d(PROFILE)
 t.config=new;o.config=new;e.config=new
 assert ref.commit(t,np.zeros(3),goal,a);original=ref.reference['extent_time_s']
 o.source['normal']=np.array([-math.cos(.079),-math.sin(.079)])
 assert ref.assess(t,checker) is not None
 assert ref.reference['extent_time_s']==original


def test_profile_only_enables_explicit_source_normal_projection():
 new=json.loads(PROFILE.read_text());old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v16.json').read_text())
 new.pop('revision');old.pop('revision');new['depth_v2']['staged_approach'].pop('source_normal_extent_projection');assert new==old

@pytest.mark.parametrize('key,value',[('uses_original_source_normal',False),('refreshes_source_time',True),('updates_semantic_identity',True),('writes_free_map',True),('motion_authority',True),('categories',['fridge'])])
def test_projection_cannot_refresh_sources_or_expand_geometry_authority(key,value):
 c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['source_normal_extent_projection'][key]=value
 with pytest.raises(ValueError):configure(c)


def test_v17_retains_the_same_one_case_three_trial_no_retry_scope():
 from test_depth_v2_single_case_stability import inputs,runner
 d=inputs();d['settings']=json.loads(PROFILE.read_text());d['authorization']['candidate']=d['settings']['revision'];runner.validate_functional_scope(**d)
 d['scope']=runner.SYNC_SINK_SCOPE;d['authorization']['scope']=d['scope'];d['names']=list(runner.SYNC_SINK_CASES);d['authorization']['cases']=d['names']
 with pytest.raises(ValueError):runner.validate_functional_scope(**d)
