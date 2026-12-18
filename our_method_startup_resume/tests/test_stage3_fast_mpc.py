import numpy as np
import pytest
from rgbnav.stage3_fast_mpc import rollout_jacobian, tracking_objective, AnalyticStage3Tracker
from rgbnav.staged_parking import StagedParkingMPC
from rgbnav.stage3_control import primitive
from test_stage3_control import Checker


def test_analytic_rollout_matches_native_actuator_model():
    rng=np.random.default_rng(7);plan=rng.uniform([-.1,-.5],[.1,.5],(8,2))
    pose=np.array([1.,-.7,3.13]);previous=np.array([.03,-.1])
    actual,jac=rollout_jacobian(pose,previous,plan)
    expected,_=StagedParkingMPC.rollout(pose,previous,plan)
    assert actual==pytest.approx(expected,abs=1e-12)


def test_tracking_gradient_matches_finite_differences_away_from_ramp_kinks():
    rng=np.random.default_rng(41);plan=rng.uniform([-.09,-.48],[.09,.48],(8,2))
    pose=np.array([-.4,.5,-.2]);velocity=np.array([.033,-.079]);servo=np.array([.06,.15])
    refs=np.tile([-.35,.48,-.1],(8,1));value,gradient=tracking_objective(plan.ravel(),pose,velocity,refs,servo)
    numerical=[]
    for i in range(plan.size):
        a=plan.ravel().copy();b=a.copy();a[i]+=1e-7;b[i]-=1e-7
        numerical.append((tracking_objective(a,pose,velocity,refs,servo)[0]-tracking_objective(b,pose,velocity,refs,servo)[0])/2e-7)
    assert gradient==pytest.approx(numerical,abs=2e-5,rel=2e-5)


def test_fast_solver_is_actually_adopted_on_free_predicted_sweep():
    tracker=AnalyticStage3Tracker([primitive(np.zeros(3),'drive',.1)],'servo_mpc')
    _,info=tracker.command(np.zeros(3),np.zeros(2),0.,Checker())
    assert info['solver']['analytic_jacobian']
    assert info['solver']['used'] and not info['solver']['deadline']
