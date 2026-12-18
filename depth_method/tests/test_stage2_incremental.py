from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_incremental import RectangleProofCache,IncrementalStage2Policy,load_incremental
from femto_dev.three_stage import measured_box_proof


def test_rectangle_cache_is_bit_identical_with_invalid_pixels_and_new_frames():
    c=load_incremental();camera=c['camera'];settings=c['mapping'];rng=np.random.default_rng(11)
    cache=RectangleProofCache();points=np.column_stack((rng.uniform(-.5,.5,150),rng.uniform(-.5,.5,150),rng.uniform(.22,2.9,150)))
    for sequence in range(3):
        depth=rng.uniform(.3,2.88,(512,512)).astype(np.float32);depth[rng.random(depth.shape)<.03]=np.nan
        expected=measured_box_proof(points,np.eye(4),depth,camera,settings,.0125,.025)
        for _ in range(2):
            got=cache.proof(points,np.eye(4),depth,camera,settings,.0125,.025,sequence)
            assert np.array_equal(expected,got)
    assert cache.hits>0 and cache.misses>0


def test_rectangle_cache_does_not_reuse_a_previous_depth_frame():
    c=load_incremental();cache=RectangleProofCache();points=np.array([[0.,0.,1.]])
    far=np.full((512,512),2.,np.float32);near=np.full_like(far,.5)
    assert cache.proof(points,np.eye(4),far,c['camera'],c['mapping'],.0125,.025,0)[0]
    assert not cache.proof(points,np.eye(4),near,c['camera'],c['mapping'],.0125,.025,1)[0]


def test_incremental_view_does_not_require_a_third_radian(monkeypatch):
    p=IncrementalStage2Policy(load_incremental(),'board');p.current_applied=np.zeros(2)
    monkeypatch.setattr(p,'_gate',lambda pose,command,duration=.4: duration*.25<=.101)
    monkeypatch.setattr(p,'_view_probes',lambda *args:np.array([[.5,0,.95]]))
    monkeypatch.setattr(p,'_view_gain',lambda *args:.001)
    command=p._begin_view(SimpleNamespace(time_s=0.),np.zeros(3),True,None,'test')
    assert command[1]!=0 and abs(p.view['yaw'])<=.10


def test_small_observation_angles_are_not_removed_by_old_deduplication(monkeypatch):
    p=IncrementalStage2Policy(load_incremental(),'board');p.current_applied=np.zeros(2)
    p.visited_views=[np.array([0.,0.,.06])]
    monkeypatch.setattr(p,'_gate',lambda *args:True)
    monkeypatch.setattr(p,'_view_probes',lambda *args:np.array([[.5,0,.95]]))
    monkeypatch.setattr(p,'_view_gain',lambda *args:.001)
    p._begin_view(SimpleNamespace(time_s=0.),np.array([0.,0.,.05]),True,None,'test')
    assert len(p.visited_views)==2 and abs(p.view['yaw']-.06)>.025


def test_short_3d_prefix_still_requires_full_gate(monkeypatch):
    p=IncrementalStage2Policy(load_incremental(),'board');calls=[]
    monkeypatch.setattr(p,'_gate',lambda q,c: calls.append(c.copy()) or (c[0]==.015 and c[1]==0))
    command=p._short_3d_prefix(np.zeros(3),np.array([1.,0,0]))
    assert command is not None and np.array_equal(command,[.015,0]) and calls
    monkeypatch.setattr(p,'_gate',lambda *args:False)
    assert p._short_3d_prefix(np.zeros(3),np.array([1.,0,0])) is None


def test_zero_command_timeout_cannot_be_reset_by_status_label_changes(monkeypatch):
    from femto_dev.stage2_rgbd import Stage2Policy
    p=IncrementalStage2Policy(load_incremental(),'board')
    def zero(*args):p.status='temporary_brake_label';return np.zeros(2)
    monkeypatch.setattr(Stage2Policy,'_travel',zero)
    p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    p._travel(SimpleNamespace(time_s=9.1),np.zeros(3),False)
    assert p.terminal and p.status=='stage2_recovery_zero_command_timeout'


def test_small_prefix_fallback_does_not_follow_a_rejected_parking_candidate(monkeypatch):
    from femto_dev.stage2_rgbd import Stage2Policy
    p=IncrementalStage2Policy(load_incremental(),'board');p.goal_assessment={'status':'rejected_obstacle'}
    def zero(*args):p.status='stage2_no_certified_observation_pose';return np.zeros(2)
    monkeypatch.setattr(Stage2Policy,'_travel',zero)
    monkeypatch.setattr(p,'corridor_goals',lambda *args:[(1.,np.array([.5,0,0]))])
    seen=[];monkeypatch.setattr(p,'_short_3d_prefix',lambda pose,goal:seen.append(goal.copy()) or np.array([.015,0]))
    assert p._travel(SimpleNamespace(time_s=0.),np.zeros(3),True)[0]>0
    assert np.array_equal(seen[0],[.5,0,0])


def test_incremental_revision_keeps_the_same_evidence_and_prior_contract():
    from femto_dev.stage2_rgbd import load_stage2
    a=load_stage2();b=load_incremental()
    assert a['camera']==b['camera'] and a['robot']==b['robot']
    assert a['development']['three_stage']==b['development']['three_stage']
