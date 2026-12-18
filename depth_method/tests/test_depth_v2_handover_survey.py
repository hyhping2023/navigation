"""A handover look uses current geometry, native gates and existing view budgets."""
from pathlib import Path
from types import SimpleNamespace
import math,json
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_slam import compose
from rgbdnav.planning import advance,wrap
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
from rgbd_v2.handover_survey import HandoverSurvey
from rgbd_v2.policy import DepthV2Policy

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v13.json'


def setup():
    c=load_nav3d(PROFILE);g=FullHeightMap(c);g.time=3.;g.revision=1;g.evidence_revision=1;g.free_at[:]=3.
    checker=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2'])
    p=SimpleNamespace(settings=c['development']['stage2_navigation'],grid=g,checker=checker,
        target=SimpleNamespace(complete_anchor=False,confirmed=lambda now:False),view_count=0,view_total_s=0.,
        odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,pose:pose),
        _gate=lambda pose,cmd:True,route='old',last_detection_s=0.)
    survey=HandoverSurvey(p.settings['depth_v2']['staged_approach']['handover_survey'])
    return c,p,survey


def frame(i):return SimpleNamespace(sequence=30+i,time_s=3.+i*.1)


def test_one_full_measured_quarter_look_is_charged_and_finishes_with_fresh_stopped_observations():
    c,p,s=setup();pose=np.zeros(3);command=np.zeros(2)
    before=(p.grid.free_at.copy(),p.grid.occupied.copy())
    for i in range(100):
        p.grid.time=frame(i).time_s
        command=s.step(p,frame(i),pose,abs(command[1])<.005)
        if command is not None:
            assert command[0]==0 and abs(command[1])<=.3
            pose=advance(pose,command,.1)
        if s.done:break
    assert s.done and s.last['status']=='one_look_complete'
    assert abs(wrap(pose[2]-math.pi/2))<=.025
    assert p.view_count==1 and 5.<p.view_total_s<=10.
    assert len(s.hold)>=3 and s.hold[-1][1]-s.hold[0][1]>=.6
    assert s.step(p,frame(101),pose,True) is None
    assert np.array_equal(before[0],p.grid.free_at) and np.array_equal(before[1],p.grid.occupied)
    assert not json.loads(json.dumps(s.last))['writes_free_map']


def test_a_current_confirmed_target_preempts_the_remaining_look_and_stops():
    c,p,s=setup();s.step(p,frame(0),np.zeros(3),True)
    p.target.complete_anchor=True;p.target.confirmed=lambda now:True
    assert np.array_equal(s.step(p,frame(10),np.zeros(3),False),[0.,0.])
    assert s.done and s.last['status']=='current_target_confirmed' and p.view_total_s==pytest.approx(1.)


@pytest.mark.parametrize('kind',['unknown','obstacle','native_gate','view_count','view_time','already_known'])
def test_an_unnecessary_or_uncertified_look_does_not_start(kind):
    c,p,s=setup()
    if kind=='unknown':p.grid.free_at[:]=-np.inf
    elif kind=='obstacle':p.grid.occupied[:]=True
    elif kind=='native_gate':p._gate=lambda pose,cmd:False
    elif kind=='view_count':p.view_count=12
    elif kind=='view_time':p.view_total_s=36.
    elif kind=='already_known':p.target.complete_anchor=True;p.target.confirmed=lambda now:True
    assert s.step(p,frame(0),np.zeros(3),True) is None and s.done


def test_braking_precedes_selection_and_a_later_native_gate_failure_stops():
    c,p,s=setup()
    assert np.array_equal(s.step(p,frame(0),np.zeros(3),False),[0.,0.])
    assert s.started is None and p.view_count==0
    assert s.step(p,frame(1),np.zeros(3),True)[1]>0
    p._gate=lambda pose,cmd:False
    assert np.array_equal(s.step(p,frame(2),np.zeros(3),False),[0.,0.]) and s.done
    assert s.last['status']=='current_motion_gate_blocked'


def test_slam_correction_reexpresses_the_selected_look_without_restarting_its_clock():
    c,p,s=setup();s.step(p,frame(0),np.zeros(3),True)
    p.odometry.source_pose=lambda anchor,pose:compose(np.array([.1,-.1,.1]),pose)
    s.step(p,frame(1),np.array([.1,-.1,.1]),False)
    assert s.last['current_goal_yaw_rad']==pytest.approx(math.pi/2+.1)
    assert s.started==3. and p.view_count==1 and p.view_total_s==pytest.approx(.1)


def test_the_look_deadline_cannot_extend_the_existing_observation_budget():
    c,p,s=setup();s.step(p,frame(0),np.zeros(3),True)
    assert np.array_equal(s.step(p,frame(100),np.zeros(3),False),[0.,0.])
    assert s.done and p.view_total_s==pytest.approx(10.)


def test_only_a_commanded_sink_to_fridge_handover_enables_the_survey():
    c=load_nav3d(PROFILE);p=DepthV2Policy(c,'sink')
    assert p.handover_survey is None
    with pytest.raises(ValueError,match='confirmed stopped arrival'):p.set_goal('fridge')
    p.terminal=True;p.status='arrived_rgbd_confirmed'
    p.set_goal('fridge');assert p.handover_survey is not None
    p.terminal=True;p.status='arrived_rgbd_confirmed'
    p.set_goal('sink');assert p.handover_survey is None


@pytest.mark.parametrize('key,value',[('maximum_s',45.),('rate_rad_s',.8),('maximum_views',12),
    ('writes_free_map',True),('motion_authority',True),('angles_rad',[math.pi])])
def test_survey_configuration_is_explicit_and_bounded(key,value):
    from rgbd_v2.staged_approach import configure
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['handover_survey'][key]=value
    with pytest.raises(ValueError):configure(c)


def test_only_new_identity_and_handover_flags_differ_from_v12_and_scope_remains_two_fixed_cases():
    from test_depth_v2_sync_functional_gate import runner
    c=json.loads(PROFILE.read_text());old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v12.json').read_text())
    authorization=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    values=dict(scope=runner.SYNC_SINK_SCOPE,names=list(runner.SYNC_SINK_CASES),duration=120.,settings=c,register_experiment=False,authorization=authorization)
    runner.validate_functional_scope(**values)
    with pytest.raises(ValueError):runner.validate_functional_scope(**dict(values,duration=121.))
    c.pop('revision');old.pop('revision')
    for key in ['qualified_identity_priority','handover_survey']:c['depth_v2']['staged_approach'].pop(key)
    assert c==old
