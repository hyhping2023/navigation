"""Keep continuous coverage without a global coarse-connector envelope."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
from rgbd_v3.trajectory import validation_samples,path_clear
from rgbdnav.planning import wrap


class Checker:
    def __init__(self,predicate=None):
        self.body=SimpleNamespace(radius=.4378);self.extra=None;self.samples=None
        self.predicate=predicate or (lambda p,e:np.ones(len(p),bool))
    def _with_extra(self,e):self.extra=e;return self
    def batch_poses(self,poses):self.samples=poses.copy();return self.predicate(poses,self.extra)


def test_coarse_actual_heading_connector_no_longer_inflates_remote_endpoint():
    path=np.array([[0.,0.,.057],[.0018,0.,0.],[.02,0.,0.]])
    c=Checker(lambda p,e:np.array([not (q[0]>.015 and e>.018) for q in p]))
    assert .015+(.0018+c.body.radius*.057)/2>.028
    assert path_clear(c,path) and .015<c.extra<.018
    assert np.array_equal(c.samples[0],path[0]) and np.array_equal(c.samples[-1],path[-1])


def test_intermediate_occupied_cell_cannot_be_skipped():
    c=Checker(lambda p,e:np.abs(p[:,0]-.05)>e)
    assert not path_clear(c,[[0.,0.,0.],[.1,0.,0.]])


def test_intermediate_rotational_obstacle_cannot_be_skipped():
    c=Checker(lambda p,e:np.abs(p[:,2]-.04)>.004)
    assert not path_clear(c,[[0.,0.,0.],[0.,0.,.08]])


def test_rotation_across_pi_uses_short_arc_and_keeps_original_nodes():
    path=np.array([[0.,0.,math.pi-.01],[.01,0.,-math.pi+.01],[.02,0.,-math.pi+.02]])
    samples=validation_samples(path)
    assert all(any(np.array_equal(p,q) for q in samples) for p in path)
    assert np.linalg.norm(np.diff(samples[:,:2],axis=0),axis=1).max()<=.003+1e-10
    assert max(abs(wrap(a)) for a in np.diff(samples[:,2]))<=.005+1e-10
    assert abs(samples[:,2]).min()>3.


def test_single_pose_still_checks_entire_tracking_margin():
    c=Checker();assert path_clear(c,[[1.,2.,0.]])
    assert c.extra==.015 and c.samples.shape==(1,3)


def test_validation_does_not_modify_committed_path():
    path=np.array([[0.,0.,.1],[.02,.01,0.]])
    original=path.copy();c=Checker();path_clear(c,path)
    assert np.array_equal(path,original)


@pytest.mark.parametrize('path',[[],[[float('nan'),0.,0.]],[[0.,0.]]])
def test_invalid_path_remains_rejected(path):
    c=Checker();assert not path_clear(c,path) and c.samples is None
