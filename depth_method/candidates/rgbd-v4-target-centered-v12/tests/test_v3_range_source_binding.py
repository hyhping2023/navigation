"""Current range and its provenance must refer to the exact same plane."""
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_approach_reference import locked, fresh
from test_v3_frontal_handover import frame


def test_fresh_raw_plane_never_gets_geometry_from_retained_candidate(policy):
    locked(policy)
    policy.target.candidate_pose=lambda gap,lateral:np.array([.9,.2,0.])
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(True,False)
    assert policy.approach_reference.last['measurement_time_s']==1.9
    assert policy.approach_reference.last['measurement_kind']=='fresh_complete_semantic_surface'


def test_current_identity_cannot_relabel_stale_associated_plane(policy):
    locked(policy);policy.target.fix.update(time_s=2.,geometry_reused=True)
    source=dict(time_s=-10.,sequence=1,surface=policy.target.fix['surface'],normal=policy.target.fix['normal'])
    policy.target.current_support.planning_geometry=lambda *a,**k:source
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(False,False)
    assert policy.approach_reference.last['reason']=='await_fresh_identity_and_range'


def test_current_support_retains_its_own_sequence_and_time(policy):
    locked(policy);policy.target.fix.update(time_s=2.,geometry_source_time_s=-10.,geometry_reused=True)
    source=dict(time_s=1.5,sequence=15,surface=policy.target.fix['surface'],normal=policy.target.fix['normal'])
    policy.target.current_support.planning_geometry=lambda *a,**k:source
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(True,False)
    assert policy.approach_reference.last['measurement_time_s']==1.5
    assert policy.approach_reference.last['measurement_sequence']==15
    assert policy.target.fix['geometry_source_time_s']==-10.


def test_missing_raw_plane_cannot_be_replaced_by_candidate_without_source(policy):
    locked(policy);policy.target.fix.pop('surface')
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(False,False)


def test_nonfinite_raw_plane_holds_motion(policy):
    locked(policy);policy.target.fix['surface']=np.array([float('nan'),0.,.8])
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(False,False)
