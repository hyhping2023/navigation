"""Recovery decisions need measured critical information, in one map frame."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from test_stage2_nav3d import rotation_view_policy,known_endpoint_after_unproductive_view,mocked_sensor_policy,obstacle


def view_with_context(strict=True):
    p=rotation_view_policy();p.settings['views']['strict_actual_observation_gain']=strict
    p.view.update(probes=[[.7,0.,1.]],initial_free=[True],initial_occupied=[False],
        context_probes=[[.8,.1,1.]],initial_context_free=[False],initial_context_occupied=[False])
    return p


def test_context_only_gain_does_not_clear_a_real_blocking_volume_recovery():
    p=view_with_context();p._finish_view(SimpleNamespace(time_s=.5),'nav3d_measured_observation_complete_replan')
    assert p.observation_effect['newly_free_context_samples']==1
    assert not p.observation_effect['measured_critical_gain']
    assert p.require_lateral_baseline and len(p.unproductive_probes)==1


def test_aborted_view_without_critical_gain_requires_a_baseline_without_renewing_budget():
    p=view_with_context();p._finish_view(SimpleNamespace(time_s=.5),'nav3d_observation_path_changed')
    assert p.require_lateral_baseline and p.view_total_s==.5
    assert not p.observation_effect['ultimate_view_executed']


def test_archived_configuration_retains_its_context_gain_behavior():
    p=view_with_context(strict=False);p._finish_view(SimpleNamespace(time_s=.5),'nav3d_measured_observation_complete_replan')
    assert not p.require_lateral_baseline


def test_unconfirmed_exploration_cannot_skip_a_required_baseline(monkeypatch):
    c=load_nav3d();c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    p.require_lateral_baseline=True
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a:None)
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Blind exploration preempted recovery')))
    requests=[];monkeypatch.setattr(p,'_begin_observation',lambda *a,**kw:requests.append(a[-1]) or np.zeros(2))
    assert not p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True).any()
    assert requests==['measured_view_requires_lateral_baseline']


def test_confirmed_target_can_still_follow_a_current_certified_route(monkeypatch):
    p=known_endpoint_after_unproductive_view(monkeypatch)
    p.settings['views']['require_lateral_before_unconfirmed_exploration']=True
    p.settings['task_motion_before_lateral_observation']=True
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Certified known target was preempted')))
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]>0 and p._gate(np.zeros(3),command)


def test_graph_reexpression_resets_gain_baseline_without_writing_new_freedom(monkeypatch):
    p=view_with_context();source=np.zeros(3)
    p.view.update(anchor_id=0,evidence_anchor_id=0,evidence_source_pose=source.tolist(),
        probes_at_source=[[.7,0.,1.]],context_probes_at_source=[[.8,.1,1.]])
    monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:np.array([.1,0.,.2]))
    old=p.grid.free_at.copy();p._reset_view_evidence_baseline()
    assert np.allclose(p.view['probes'][0],[.1+.7*np.cos(.2),.7*np.sin(.2),1.])
    assert p.view['initial_free']==[True] and p.view['baseline_reset_after_geometry_change']
    assert np.array_equal(p.grid.free_at,old)
    p._finish_view(SimpleNamespace(time_s=.5),'nav3d_measured_observation_complete_replan')
    assert not p.observation_effect['measured_critical_gain'] and p.require_lateral_baseline


def test_hold_revalidation_cannot_borrow_pre_correction_flags_or_time_budget(monkeypatch):
    p,frame,_,_=mocked_sensor_policy(monkeypatch)
    p.settings['views']['reanchor_hold_evidence_on_graph_change']=True
    p.grid.free_at[:]=0.;p.grid.revision+=1;p.grid.geometry_epoch+=1
    p.view=dict(started=-2.,mode='observe',until=-.1,observed_sequences=[7,8],
        probes=[[.7,0.,1.]],context_probes=[],initial_free=[False],initial_occupied=[False])
    p.step_native(frame)
    assert p.view['observed_sequences']==[] and p.view['initial_free']==[True]
    assert p.view['started']==-2. and p.view_total_s==0.


def test_saved_unproductive_probes_follow_their_source_anchor_without_mutating_the_record(monkeypatch):
    p=rotation_view_policy();p._remember_unproductive_probes([[.7,0.,1.]])
    old=p.unproductive_probes.copy();monkeypatch.setattr(p.odometry,'source_pose',lambda anchor,pose:np.asarray(pose)+[0.,0.,.2])
    assert np.allclose(p._current_unproductive_probes()[0],[.7*np.cos(.2),.7*np.sin(.2),1.])
    assert np.array_equal(p.unproductive_probes,old)


def test_a_new_measured_critical_obstacle_is_useful_information_under_strict_gain():
    p=view_with_context();point=[.7,0.,float(p.grid.z[-2])]
    p.view.update(probes=[point],initial_free=[True],initial_occupied=[False])
    obstacle(p.grid,point)
    p._finish_view(SimpleNamespace(time_s=.5),'nav3d_measured_observation_complete_replan')
    assert p.observation_effect['measured_critical_gain'] and not p.require_lateral_baseline
