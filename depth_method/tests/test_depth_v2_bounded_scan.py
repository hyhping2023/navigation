"""Bounded actual-yaw startup scan; every command remains rotation-only."""
import numpy as np
from rgbd_v2.startup_handoff import BoundedStartupScan,wrap


def scan():return BoundedStartupScan(dict(maximum_center_drift_m=.02,scan_angle_rad=-np.pi/2,scan_end_hold_s=1.))


def test_scan_looks_left_then_returns_to_the_original_heading():
    s=scan();yaw=0.;command=np.zeros(2);phases=[]
    for step in range(250):
        stopped=abs(command[1])<.005
        command,status=s.step([0,0,yaw],step*.1,stopped,False)
        assert command[0]==0 and abs(command[1])<=.6
        phases.append(s.phase);yaw+=command[1]*.1
        if s.phase=='center_hold' and s.allow_handover:break
    assert 'left_hold' in phases and 'right_hold' in phases and 'return' in phases
    assert abs(yaw)<.025 and s.allow_handover and s.failure is None
    assert s.views>=3


def test_a_confirmed_target_centers_the_scan_without_skipping_bilateral_evidence():
    s=scan();s.step([0,0,0],0.,True,False)
    command,_=s.step([0,0,-.5],1.,False,True,-.4)
    assert command[0]==0 and not s.allow_handover and s.phase=='left'
    assert s.departure_offset==-.4


def test_timeout_and_center_drift_remain_zero_motion_failures():
    s=scan();s.step([0,0,0],0.,True,False)
    assert not s.step([0,0,-.5],30.,True,False)[0].any() and s.failure=='bounded_startup_timeout'
    s=scan();s.step([0,0,0],0.,True,False)
    assert not s.step([.021,0,0],.1,True,False)[0].any() and s.failure=='bounded_startup_center_drift'


def test_observation_handover_can_face_away_without_any_stage1_translation():
    s=scan();s.settings['handover_heading_offset_rad']=np.pi;yaw=0.;command=np.zeros(2)
    for step in range(300):
        command,_=s.step([0,0,yaw],step*.1,abs(command[1])<.005,False)
        assert command[0]==0 and abs(command[1])<=.6
        yaw+=command[1]*.1
        if s.phase=='center_hold':break
    assert s.allow_handover and s.failure is None
    assert abs(np.arctan2(np.sin(yaw-np.pi),np.cos(yaw-np.pi)))<.025


def test_weak_back_view_returns_to_a_measured_rich_view_before_translation():
    s=scan();s.settings.update(handover_heading_offset_rad=np.pi,minimum_translation_features=100,retarget_weak_handover=True)
    yaw=0.;command=np.zeros(2);ready=False
    for i in range(300):
        stopped=abs(command[1])<.005;count=500 if abs(wrap(yaw))<.1 else 40
        ready=s.observe_translation_quality([0,0,yaw],i,i*.1,stopped,count)
        command,_=s.step([0,0,yaw],i*.1,stopped,False)
        assert command[0]==0 and abs(command[1])<=.6
        if s.phase=='center_hold' and ready and s.retargeted_weak_handover:break
        yaw+=command[1]*.1
    assert i*.1<30 and s.failure is None and ready
    assert s.retargeted_weak_handover and abs(wrap(yaw))<.1
    assert abs(s.baseline_motion_offset)<.1 and s.best_translation_view['source_sequence']<i


def test_no_unobserved_heading_is_invented_when_all_views_are_weak():
    s=scan();s.settings.update(minimum_translation_features=100,retarget_weak_handover=True)
    s.step([0,0,0],0.,True,False);s.phase='center_hold'
    assert not s.observe_translation_quality([0,0,0],1,.1,True,40)
    assert s.best_translation_view is None and s.handover_goal_progress is None


def test_a_moving_rich_frame_does_not_supply_a_stopped_handover_heading():
    s=scan();s.settings.update(minimum_translation_features=100,retarget_weak_handover=True)
    s.step([0,0,0],0.,True,False)
    s.observe_translation_quality([0,0,.2],1,.1,False,2000)
    assert s.best_translation_view is None


def test_a_rich_opposite_view_keeps_the_existing_observation_direction():
    s=scan();s.settings.update(minimum_translation_features=100,retarget_weak_handover=True)
    s.step([0,0,0],0.,True,False);s.phase='center_hold'
    assert s.observe_translation_quality([0,0,np.pi],1,.1,True,1000)
    assert not s.retargeted_weak_handover and s.baseline_motion_offset is None
