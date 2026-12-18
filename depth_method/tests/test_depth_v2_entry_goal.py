import numpy as np
from rgbd_v2.entry_goal import EntryGoalCommit


def latch():
    return EntryGoalCommit(dict(maximum_s=45.,maximum_live_shift_m=.2,maximum_live_yaw_rad=.15))


def test_small_live_changes_keep_the_intermediate_goal_stable():
    c=latch();reanchor=lambda anchor,goal:goal
    first=c.choose([1,2,.1],0,1,0,reanchor,.4,lambda q:False)
    second=c.choose([1.1,2.04,.14],1,11,0,reanchor,.4,lambda q:False)
    assert np.array_equal(first,second) and c.commits==1
    assert not c.last['motion_authority']


def test_graph_reanchoring_is_applied_before_live_change_comparison():
    c=latch();c.choose([1,2,.1],0,1,0,lambda a,q:q,.4,lambda q:False)
    shifted=lambda a,q:np.asarray(q)+[1,0,0]
    result=c.choose([2.02,2,.1],1,11,0,shifted,.4,lambda q:False)
    assert np.allclose(result,[2,2,.1]) and c.commits==1


def test_positive_entry_obstacle_releases_only_the_goal_reference():
    c=latch();c.choose([1,2,0],0,1,0,lambda a,q:q,.4,lambda q:False)
    queries=[]
    def occupied(q):queries.append(q.copy());return True
    result=c.choose([1.1,2,0],1,11,0,lambda a,q:q,.4,occupied)
    assert np.allclose(queries[0],[.6,2,0]) and np.allclose(result,[1.1,2,0])
    assert c.last['status']=='entry_measured_obstacle' and not c.last['motion_authority']


def test_real_target_change_and_deadline_release_reference():
    c=latch();c.choose([1,2,0],0,1,0,lambda a,q:q,.4,lambda q:False)
    assert np.allclose(c.choose([1.3,2,0],1,11,0,lambda a,q:q,.4,lambda q:False),[1.3,2,0])
    assert c.last['status']=='live_target_moved'
    c.choose([1.3,2,0],47,470,0,lambda a,q:q,.4,lambda q:False)
    assert c.last['status']=='entry_commit_expired'
