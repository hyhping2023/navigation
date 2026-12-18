"""Renew only after real supported progress, once per completed recovery."""
import numpy as np
import pytest
from rgbnav.recovery_progress import RecoveryProgressBudget


def budget(target=True):
    result=RecoveryProgressBudget()
    result.begin(0.,np.zeros(3),target_xy=[3.,0.] if target else None,known_area_m2=10.)
    return result


def test_verified_forward_task_progress_can_renew_once_and_cannot_repeat_without_new_completion():
    item=budget();granted=[]
    for tick in range(1,31):
        ready,info=item.observe(tick*.1,[tick*.03,0.,0.],forward_velocity=.3,
            ordinary_checked=True,pose_good=True,known_area_m2=10.)
        if ready:granted.append(tick)
    assert len(granted)==1 and granted[0]>=20 and item.renewals==1
    assert not item.armed and not info.get('authorizes_movement',False)


@pytest.mark.parametrize('mode',['stationary_jitter','pure_rotation','short_shuttle','pose_jump','bad_pose','unchecked_motion'])
def test_motion_without_verified_new_task_progress_cannot_renew(mode):
    item=budget()
    for tick in range(1,101):
        stamp=tick*.1;pose=np.array([tick*.03,0.,0.]);velocity=.3
        if mode=='stationary_jitter':pose[:2]=[.01*(-1)**tick,0.];velocity=0.
        if mode=='pure_rotation':pose[:2]=0.;pose[2]=tick*.1;velocity=0.
        if mode=='short_shuttle':pose[0]=.15*np.sin(tick*.1)
        if mode=='pose_jump':pose[0]=tick*1.
        ready,_=item.observe(stamp,pose,forward_velocity=velocity,ordinary_checked=mode!='unchecked_motion',
            pose_good=mode!='bad_pose',known_area_m2=10.)
        assert not ready
    assert item.renewals==0


def test_new_observed_area_can_support_a_detour_when_no_target_is_yet_confirmed():
    item=budget(target=False);granted=[]
    for tick in range(1,25):
        ready,_=item.observe(tick*.1,[0.,tick*.03,0.],forward_velocity=.3,
            ordinary_checked=True,pose_good=True,known_area_m2=10.+tick*.02)
        if ready:granted.append(tick)
    assert len(granted)==1
