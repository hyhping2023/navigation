"""Stationary repeats cannot create unlimited normal-loop map rebuilding."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import load_nav3d,Nav3DPolicy
from femto_dev.stage2_slam import KeyframeSLAM
from femto_dev.navigation import NativeAdapter


def config():return load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json')


def fixture(excursion):
    slam=KeyframeSLAM(config(),NativeAdapter(config()))
    slam.settings.update(loop_min_separation=1,loop_min_age_s=0.)
    descriptors=np.random.default_rng(4).integers(0,256,(48,32),dtype=np.uint8)
    poses=[np.zeros(3),np.array([excursion,0.,0.]),np.zeros(3)]
    slam.keyframes=[SimpleNamespace(time_s=float(i),odom_pose=q,descriptors=descriptors) for i,q in enumerate(poses)]
    slam.graph.nodes=[q.copy() for q in poses]+[np.zeros(3)]
    current=SimpleNamespace(time_s=10.,odom_pose=np.zeros(3),map_pose=np.zeros(3),descriptors=descriptors)
    return slam,current


def test_stationary_repeat_is_not_a_normal_loop_but_loss_relocalization_remains_available():
    slam,current=fixture(.002)
    assert slam._candidates(current)==[]
    assert slam.insufficient_excursion_loop_candidates>0
    assert 0 in slam._candidates(current,relocalizing=True)


def test_real_out_and_back_retains_its_normal_loop_candidate():
    slam,current=fixture(.5)
    assert 0 in slam._candidates(current)


def test_numerically_redundant_loop_does_not_optimize_or_rebuild(monkeypatch):
    import femto_dev.stage2_slam as module
    slam,current=fixture(.5)
    monkeypatch.setattr(slam,'_candidates',lambda *args:[0])
    monkeypatch.setattr(module,'verified_registration',lambda *args:(np.array([.001,0.,.001]),{}))
    monkeypatch.setattr(slam.graph,'optimize',lambda:(_ for _ in ()).throw(AssertionError('redundant optimization')))
    assert not slam._try_loop(current,3)
    assert slam.redundant_normal_loop_candidates==1 and slam.correction_revision==0 and not slam.graph.edges


def test_informative_measured_loop_can_still_correct_the_graph(monkeypatch):
    import femto_dev.stage2_slam as module
    slam,current=fixture(.5)
    monkeypatch.setattr(slam,'_candidates',lambda *args:[0])
    monkeypatch.setattr(module,'verified_registration',lambda *args:(np.array([.03,0.,.01]),{'inliers':80}))
    assert slam._try_loop(current,3)
    assert slam.graph.accepted_loops==1 and slam.correction_revision==1


def test_precision_goal_behind_robot_returns_to_forward_planning_without_reverse(monkeypatch):
    p=Nav3DPolicy(config(),'board');p.stage=3
    p.target=SimpleNamespace(confirmed=lambda stamp:True,goal=lambda:np.array([-.04,0.,0.]))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *args:(dict(status='certified_endpoint'),None))
    command=p._align(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert p.stage==2 and not command.any() and not p.approach_corridor_prepared
    assert p.status=='nav3d_close_goal_behind_forward_only_replan'
