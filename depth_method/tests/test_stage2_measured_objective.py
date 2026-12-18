"""An observation ends on its measured objective, with honest endpoint status."""
from types import SimpleNamespace
import numpy as np
from test_stage2_nav3d import rotation_view_policy,obstacle


def objective_policy():
    p=rotation_view_policy();p.settings['views']['finish_after_measured_critical_gain']=True
    p.settings['views']['strict_actual_observation_gain']=True
    p.view.update(initial_source_sequence=0,probes=[[.7,0.,1.],[.8,0.,1.]],initial_free=[False,False],
        initial_occupied=[False,False],pose=[0.,0.,-.24])
    p.visited_views=[np.array([0.,0.,-.24])]
    return p


def test_all_measured_blockers_stop_the_view_without_claiming_its_endpoint():
    p=objective_policy();pose=np.zeros(3)
    assert not p._critical_view_objective_resolved(SimpleNamespace(time_s=.1,sequence=1),pose)
    command=p._execute_observation(SimpleNamespace(time_s=.3,sequence=3),pose,False)
    assert not command.any() and p.view['mode']=='observe' and p.view['early_measured_completion']
    assert p.view['started']==0. and p.view_total_s==0. and p.view['observed_sequences']==[]
    assert np.array_equal(p.visited_views[-1],pose)


def test_partial_critical_gain_cannot_cancel_the_remaining_observation(monkeypatch):
    p=objective_policy();monkeypatch.setattr(p,'_measured_probe_free',lambda pts:np.array([True,False]))
    assert not p._critical_view_objective_resolved(SimpleNamespace(time_s=.3,sequence=3),np.zeros(3))
    assert p.view['mode']=='move'


def test_a_prediction_or_context_gain_is_not_a_measured_critical_objective(monkeypatch):
    p=objective_policy();p.view.update(predicted_gain=1e9,context_probes=[[.9,.1,1.]],initial_context_free=[False])
    monkeypatch.setattr(p,'_measured_probe_free',lambda pts:np.zeros(len(pts),bool))
    assert not p._critical_view_objective_resolved(SimpleNamespace(time_s=.3,sequence=3),np.zeros(3))


def test_real_obstacles_resolve_an_information_task_but_do_not_become_free(monkeypatch):
    p=objective_policy();point=[.7,0.,float(p.grid.z[-2])]
    p.view.update(probes=[point],initial_free=[False],initial_occupied=[False])
    obstacle(p.grid,point);monkeypatch.setattr(p,'_measured_probe_free',lambda pts:np.zeros(len(pts),bool))
    assert p._critical_view_objective_resolved(SimpleNamespace(time_s=.3,sequence=3),np.zeros(3))
    assert p.grid.evidence_summary([point])['occupied'][0]


def test_early_completion_still_needs_stopped_frames_and_charges_elapsed_time():
    p=objective_policy();pose=np.zeros(3)
    p._execute_observation(SimpleNamespace(time_s=.3,sequence=3),pose,False)
    p._execute_observation(SimpleNamespace(time_s=.4,sequence=4),pose,True)
    assert p.view is not None
    p._execute_observation(SimpleNamespace(time_s=1.,sequence=10),pose,True)
    assert p.view is None and p.view_total_s==1.
    assert p.observation_effect['measured_critical_gain'] and p.observation_effect['early_measured_completion']
    assert not p.observation_effect['ultimate_view_executed'] and p.observation_effect['source_sequences']==[4,10]


def test_a_preparatory_prefix_keeps_its_unfinished_observation_intent():
    p=objective_policy();p.view['preparatory']=True
    assert not p._critical_view_objective_resolved(SimpleNamespace(time_s=.3,sequence=3),np.zeros(3))
    assert p.view['mode']=='move'


def test_measured_early_completion_cannot_overrun_the_total_view_budget():
    p=objective_policy();p.view_total_s=p.settings['views']['total_budget_s']-.2
    assert not p._execute_observation(SimpleNamespace(time_s=.3,sequence=3),np.zeros(3),True).any()
    assert p.view is None and p.stage2_failure=='nav3d_observation_total_budget_exhausted'
