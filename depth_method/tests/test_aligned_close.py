from types import SimpleNamespace
import numpy as np
from femto_dev.aligned_close import AlignedClosePolicy,load_aligned_close
from femto_dev.close_approach import load_close


def test_aligned_profile_keeps_distance_prior_and_old_heading_profile():
    old=load_close();new=load_aligned_close()
    assert old['development']['close_approach']['yaw_tolerance_rad']==.10
    assert new['development']['close_approach']['yaw_tolerance_rad']==.012
    assert new['development']['station_standoff_from_measured_surface_m']==old['development']['station_standoff_from_measured_surface_m']
    assert new['development']['three_stage']==old['development']['three_stage']


def test_old_nearfield_heading_must_turn_without_advancing():
    p=AlignedClosePolicy(load_aligned_close(),'board');p.stage=3;p.checker.anchor=np.zeros(3)
    p.target=SimpleNamespace(confirmed=lambda t:True,fix={'sequence':1},goal=lambda:np.array([.015,0,.06]))
    command=p._align(SimpleNamespace(time_s=0.),np.zeros(3),True)
    assert command[0]==0 and 0<command[1]<=.20 and not p.terminal


def test_tight_final_heading_still_requires_distinct_stopped_images():
    p=AlignedClosePolicy(load_aligned_close(),'board');p.stage=3
    p.target=SimpleNamespace(confirmed=lambda t:True,fix={'sequence':1},goal=lambda:np.array([.015,0,.008]))
    p._align(SimpleNamespace(time_s=0.),np.zeros(3),True)
    p._align(SimpleNamespace(time_s=.5),np.zeros(3),True)
    assert not p.terminal
    p.target.fix['sequence']=2;p._align(SimpleNamespace(time_s=.6),np.zeros(3),True)
    assert p.terminal


def test_unobserved_alignment_sweep_cannot_be_exempted(monkeypatch):
    p=AlignedClosePolicy(load_aligned_close(),'board')
    monkeypatch.setattr(p.checker,'batch_poses',lambda poses:np.zeros(len(poses),bool))
    assert p._precision(np.array([1.,0.,0.]),np.array([1.,0.,.1])) is None
