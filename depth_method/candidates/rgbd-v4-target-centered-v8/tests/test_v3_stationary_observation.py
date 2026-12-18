"""A stopped observation needs the physical circle; movement keeps its reserve."""
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_frontal_handover import verify,frame


def narrow_pose(policy):
    ij=policy.grid.cells(np.array([[.5,0.]]))[0]
    policy.grid.occupied[ij[0]:,:,0]=True
    policy.grid.hit_z[ij[0]:,:]=.8;policy.grid.revision+=1
    circle=policy._refresh_circle();routes=policy._planning_circle()
    for x in np.linspace(0.,.08,81):
        pose=np.array([x,0.,0.])
        if circle.clear(pose) and not routes.clear(pose):return pose
    raise AssertionError('Fixture must separate physical and reserved circles')


def test_narrow_physical_circle_allows_stationary_current_observation(policy):
    f=verify(policy);pose=narrow_pose(policy);f.prefer_current_view=True
    assert f._view(policy,frame(),pose)
    assert np.allclose(f.candidate.staging[:2],pose[:2])
    assert not policy._planning_circle().clear(pose)
    assert policy.stage==2 and not policy.entry_committed
    command,done=f._follow(policy,frame(),pose,True,f.candidate.staging,.04)
    assert not command.any() and done


def test_narrow_stationary_pivot_still_passes_original_native_brakes(policy,monkeypatch):
    f=verify(policy);pose=narrow_pose(policy)
    monkeypatch.setattr(policy,'_waiting_for_pivot_reference',lambda command:False)
    command,done=f._pivot(policy,pose,.5,True,.02)
    assert command[0]==0 and command[1]==.4 and not done
    assert policy._lease_safe(pose,np.zeros(2),command)
    assert policy.transit_clearance_diagnostic['required_reserve_m']==0.
    assert not policy._planning_circle().clear(pose)
