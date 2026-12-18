import numpy as np
from rgbnav.admissible_terminal import AdmissibleTerminalMPC


def test_admitted_stopping_pose_remains_inside_original_verifier():
    class Wall:
        def batch_poses(self, poses):
            return np.asarray(poses)[:,0]<=-.015
        def obstacle_residual(self, poses):
            return np.maximum(0.,np.asarray(poses)[:,0]+.015)/.02
    controller=AdmissibleTerminalMPC()
    command,info=controller.command(np.array([-.1,0.,0.]),np.zeros(2),0.,Wall())
    assert np.linalg.norm(controller.target[:2])<=.020
    assert controller.target[0]<=-.015
    assert info['goal_selection']['unchanged_online_tolerance_m']==.025
    assert info['goal_selection']['unchanged_scoring_tolerance_m']==.03
    assert command[0]>0


def test_no_admitted_pose_never_relaxes_the_stopping_set():
    class Blocked:
        def batch_poses(self, poses):return np.zeros(len(poses),bool)
    command,info=AdmissibleTerminalMPC().command(np.array([.1,.1,0.]),np.zeros(2),0.,Blocked())
    np.testing.assert_equal(command,np.zeros(2))
    assert info['reason']=='no_admitted_pose_inside_original_stopping_set'
