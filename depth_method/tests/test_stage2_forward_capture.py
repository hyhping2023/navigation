"""A still-forward updated target need not send a prepared robot behind itself."""
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d


def policy():
    c=load_nav3d();c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.approach_corridor_prepared=True
    return p


def test_recorded_target_update_keeps_the_forward_approach_goal():
    p=policy();q=np.array([.32418487831752446,-1.2515259884064198,-2.628804646164214])
    goal=np.array([.11515490053105437,-1.5248511151863626,-2.7981219202233727])
    chosen,prepared=p._target_approach_goal(q,goal)
    assert prepared and np.array_equal(chosen,goal) and p.approach_corridor_diagnostics['forward_capture_candidate']
    assert not p.approach_corridor_diagnostics['motion_authority']


def test_disabled_archived_capture_retains_its_old_entry_behavior():
    p=policy();p.settings['target_approach_corridor']['forward_capture']['enabled']=False
    q=np.array([.32418487831752446,-1.2515259884064198,-2.628804646164214])
    goal=np.array([.11515490053105437,-1.5248511151863626,-2.7981219202233727])
    chosen,prepared=p._target_approach_goal(q,goal)
    assert not prepared and not np.allclose(chosen,goal)


def test_capture_cannot_skip_initial_entry_preparation():
    p=policy();p.approach_corridor_prepared=False
    _,prepared=p._target_approach_goal(np.array([-.3,.15,0.]),np.zeros(3))
    assert not prepared


def test_an_excessive_lateral_change_still_requires_repositioning():
    p=policy();_,prepared=p._target_approach_goal(np.array([-.3,.25,0.]),np.zeros(3))
    assert not prepared


def test_a_goal_behind_the_robot_does_not_get_forward_authority():
    p=policy();_,prepared=p._target_approach_goal(np.array([.1,0.,0.]),np.zeros(3))
    assert not prepared and not p.approach_corridor_diagnostics['forward_capture_candidate']


def test_yaw_reset_remains_in_force_even_inside_the_positional_capture_band():
    p=policy();p.settings['target_approach_corridor']['forward_capture']['keep_prepared_while_goal_forward']=False
    _,prepared=p._target_approach_goal(np.array([-.3,.1,-.6]),np.zeros(3))
    assert not prepared


def test_capture_does_not_write_geometry_or_change_docking_tolerances():
    p=policy();before=p.grid.free_at.copy();docking=p.settings['docking'].copy()
    p._target_approach_goal(np.array([-.3,.15,0.]),np.zeros(3))
    assert np.array_equal(before,p.grid.free_at) and p.settings['docking']==docking
