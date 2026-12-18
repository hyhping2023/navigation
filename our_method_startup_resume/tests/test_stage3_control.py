import numpy as np
import pytest
from rgbnav.stage3_control import checked_route, Stage3Tracker, primitive


class Checker:
    def __init__(self,blocked=False):self.blocked=blocked;self.calls=[]
    def batch_poses(self,poses,**kwargs):
        q=np.asarray(poses);self.calls.append(q.copy());return np.full(len(q),not self.blocked)


def test_route_terminates_at_geometric_goal_and_checks_native_samples():
    checker=Checker();goal=np.array([.12,.035,.12])
    stages,info=checked_route(np.zeros(3),goal,checker,budget_s=1.)
    assert info['passed'] and stages[-1].poses[-1]==pytest.approx(goal,abs=1e-8)
    assert checker.calls and len(checker.calls[-1])>30
    assert info['planned_reversals']<=1


def test_no_route_when_current_map_rejects_every_sweep():
    stages,info=checked_route(np.zeros(3),np.array([.1,0.,0.]),Checker(True),budget_s=1.)
    assert not stages and not info['passed']


@pytest.mark.parametrize('mode',['servo','servo_mpc'])
def test_pure_heading_adjustment_never_requests_translation(mode):
    stages=[primitive(np.zeros(3),'turn',.15)]
    tracker=Stage3Tracker(stages,mode)
    command,info=tracker.command(np.zeros(3),np.zeros(2),0.,Checker())
    assert command[0]==0. and command[1]>0.


@pytest.mark.parametrize('gear',[1,-1])
def test_tracker_keeps_committed_drive_direction(gear):
    tracker=Stage3Tracker([primitive(np.zeros(3),'drive',gear*.10)],'servo_mpc')
    command,info=tracker.command(np.zeros(3),np.zeros(2),0.,Checker())
    assert command[0]*gear>=0 and abs(command[0])<=.12


def test_failed_prediction_falls_back_to_current_servo():
    tracker=Stage3Tracker([primitive(np.zeros(3),'drive',.1)],'servo_mpc')
    command,info=tracker.command(np.zeros(3),np.zeros(2),0.,Checker(True))
    assert not info['solver']['used']
    assert command==pytest.approx(info['servo_vw'])
