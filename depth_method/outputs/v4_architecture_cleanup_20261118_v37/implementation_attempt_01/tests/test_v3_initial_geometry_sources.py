"""The fused approach reference must bind the selected plane AND centre."""
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_frontal_handover import frame


def setup(policy,monkeypatch):
    target=policy.target
    target.fix=dict(sequence=20,time_s=2.,geometry_source_sequence=20,geometry_source_time_s=2.,
                    geometry_reused=False,finite_surface_validated=True,
                    surface=np.array([.8,0.,.83]),normal=np.array([-1.,0.]))
    target.complete_anchor=True;policy.frontal.observe_since=.5
    monkeypatch.setattr(target,'confirmed',lambda stamp:True)
    monkeypatch.setattr(target.current_support,'planning_geometry',lambda fix:None)
    return target


def test_fresh_raw_reference_uses_same_geometry_and_source(policy,monkeypatch):
    target=setup(policy,monkeypatch);d=target.candidate_pose_evidence(.12,0.)
    assert d['time_s']==2. and d['sequence']==20
    assert np.allclose(d['goal'],target.candidate_pose(.12,0.))
    assert policy.frontal._sample(policy,frame(2.1),np.zeros(3))['stamp']==2.


def test_fresh_semantics_cannot_refresh_selected_old_support_plane(policy,monkeypatch):
    target=setup(policy,monkeypatch)
    support=dict(surface=np.array([.9,.1,.83]),normal=np.array([-1.,0.]),time_s=-10.,sequence=1,target_extent=None)
    monkeypatch.setattr(target.current_support,'planning_geometry',lambda fix:support)
    d=target.candidate_pose_evidence(.12,0.)
    assert d['time_s']==-10. and d['sequence']==1
    assert policy.frontal._sample(policy,frame(2.1),np.zeros(3)) is None


def test_selected_current_support_with_old_target_centre_is_still_old_geometry(policy,monkeypatch):
    target=setup(policy,monkeypatch);target.fix.update(geometry_source_time_s=-10.,geometry_source_sequence=1,geometry_reused=True)
    support=dict(surface=np.array([.8,0.,.83]),normal=np.array([-1.,0.]),time_s=2.,sequence=20,target_extent=None)
    monkeypatch.setattr(target.current_support,'planning_geometry',lambda fix:support)
    assert target.candidate_pose_evidence(.12,0.)['time_s']==-10.
    assert policy.frontal._sample(policy,frame(2.1),np.zeros(3)) is None


def test_fresh_selected_extent_and_plane_can_form_a_new_reference(policy,monkeypatch):
    target=setup(policy,monkeypatch);target.fix.update(geometry_source_time_s=-10.,geometry_source_sequence=1,geometry_reused=True)
    support=dict(surface=np.array([.8,.05,.83]),normal=np.array([-1.,0.]),time_s=2.,sequence=20,
                 target_extent=dict(time_s=1.9,sequence=19))
    monkeypatch.setattr(target.current_support,'planning_geometry',lambda fix:support)
    sample=policy.frontal._sample(policy,frame(2.1),np.zeros(3))
    assert sample['stamp']==1.9 and sample['sequence']==19
    assert [s['time_s'] for s in sample['components']]==[2.,1.9]
    assert target.fix['geometry_source_time_s']==-10.
