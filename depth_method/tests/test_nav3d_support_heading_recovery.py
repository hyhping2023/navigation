"""A stale near support needs certified orientation, then fresh range."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d


def fixture():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_r53.json')
    c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2;p.approach_corridor_prepared=True
    p.grid.time=2.;p.grid.free_at[:]=2.;p.grid.current_pose=np.zeros(3)
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=0.,geometry_source_time_s=0.),
        current_support=SimpleNamespace(planning_geometry=lambda fix:None),goal=lambda:np.array([.2,0.,-.8]))
    return p


def test_stale_support_turns_toward_registered_docking_heading_with_full_gate():
    p=fixture();command=p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),np.array([.06,0.]))
    assert command[0]==0 and -.25<=command[1]<0
    assert p.status=='nav3d_certified_current_support_heading_recovery' and p._gate(np.zeros(3),command)
    assert p.target.fix['time_s']==0. and p.target.current_support.planning_geometry(p.target.fix) is None


def test_unknown_sweep_cannot_be_authorized_by_remembered_heading():
    p=fixture();p.grid.free_at[:]=-np.inf;p.grid.revision+=1
    command=p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),np.array([.06,0.]))
    assert not command.any() and p.status=='nav3d_current_support_measurement_required'


def test_valid_current_support_keeps_certified_forward_command():
    p=fixture();p.target.current_support.planning_geometry=lambda fix:dict(sequence=20)
    command=np.array([.06,0.]);assert np.array_equal(p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),command),command)


def test_small_heading_error_waits_for_measurement_instead_of_creeping():
    p=fixture();p.target.goal=lambda:np.array([.2,0.,-.04])
    command=p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),np.array([.06,0.]))
    assert not command.any() and p.status=='nav3d_current_support_measurement_required'


def test_expired_target_cannot_start_a_heading_recovery():
    p=fixture();p.target.fix.update(time_s=-61.,geometry_source_time_s=-61.)
    command=p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),np.array([.06,0.]))
    assert not command.any()


def test_stage_three_recovery_retains_its_angular_cap():
    p=fixture();p.stage=3
    command=p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),np.array([.03,0.]))
    assert command[0]==0 and -.2<=command[1]<0


def test_unselected_recovery_preserves_original_stale_range_stop():
    p=fixture();p.settings['current_support_geometry']['recover_heading_when_stale']=False
    assert not p._guard_current_support_range(SimpleNamespace(time_s=2.),np.zeros(3),np.array([.06,0.])).any()
