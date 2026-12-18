"""Stop redundant connection queries without changing the selected endpoint."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_docking3d import DockingCandidates


def candidate(standoff=.12, offset=0., status='certified_endpoint', identifier=0):
    return dict(standoff_m=standoff,tangent_offset_m=offset,status=status,
                goal_se2=[float(identifier),0.,0.])


def select(candidates, outcomes, enabled):
    settings=dict(stop_after_provably_best_connection=enabled,
                  maximum_joint_route_queries=3,observation_standoff_extra_m=.48)
    selector=DockingCandidates({'development':{'stage2_navigation':{'docking':settings}}})
    selector.last=deepcopy(candidates)
    tracker=SimpleNamespace(fix={'normal':np.array([0.,1.])},selected_parameters=None)
    calls=[]
    class Planner:
        def route(self, checker, pose, goal, **kwargs):
            identifier=int(goal[0]);calls.append(identifier)
            complete,commands=outcomes[identifier]
            return dict(complete=complete,commands=[None]*commands,progress_m=.5,
                        map_revision=1,exit_reason='complete' if complete else 'blocked')
    chosen,goal,records=selector.select_connected(tracker,None,np.zeros(3),Planner(),
        candidates[0],np.asarray(candidates[0]['goal_se2']))
    return chosen,goal,calls,records


def test_complete_best_endpoint_skips_strictly_worse_queries():
    candidates=[candidate(identifier=0),candidate(.145,identifier=1),candidate(.17,identifier=2)]
    outcomes={0:(True,10),1:(True,1),2:(False,0)}
    original=select(candidates,outcomes,False);fast=select(candidates,outcomes,True)
    assert original[0]==fast[0] and np.array_equal(original[1],fast[1])
    assert original[2]==[0,1,2] and fast[2]==[0]
    assert fast[3][0]['complete']


def test_equal_rank_keeps_command_count_tie_break():
    candidates=[candidate(offset=.04,identifier=0),candidate(offset=-.04,identifier=1),
                candidate(offset=.075,identifier=2)]
    outcomes={0:(True,10),1:(True,1),2:(True,0)}
    original=select(candidates,outcomes,False);fast=select(candidates,outcomes,True)
    assert original[0]==fast[0] and fast[0]['goal_se2'][0]==1
    assert fast[2]==[0,1]


def test_failed_preferred_endpoint_still_searches_pending_observation_approach():
    candidates=[candidate(status='pending_depth_evidence',identifier=0),
                candidate(.17,identifier=1),candidate(.145,status='pending_depth_evidence',identifier=2)]
    outcomes={0:(True,2),1:(False,0),2:(True,1)}
    original=select(candidates,outcomes,False);fast=select(candidates,outcomes,True)
    assert original[0]==fast[0] and fast[0]['status']=='pending_depth_evidence'
    assert fast[2]==[1,0]
    assert all(r['planning_role']=='observation_approach' for r in fast[3] if r['complete'])


def test_equivalent_choices_across_mixed_catalogs_and_rejection_patterns():
    rng=np.random.default_rng(20261101)
    for _ in range(100):
        candidates=[candidate(float(rng.choice([.12,.145,.17])),float(rng.choice([0.,.04,-.04,.075])),
            str(rng.choice(['certified_endpoint','pending_depth_evidence','rejected_obstacle'])),i)
            for i in range(8)]
        outcomes={i:(bool(rng.integers(0,2)),int(rng.integers(1,30))) for i in range(8)}
        original=select(candidates,outcomes,False);fast=select(candidates,outcomes,True)
        assert original[0]==fast[0] and np.array_equal(original[1],fast[1])
        assert len(fast[2])<=len(original[2])
