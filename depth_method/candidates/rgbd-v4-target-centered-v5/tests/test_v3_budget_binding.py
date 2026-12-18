"""Budget binding must survive new revisions and fail before launching motion."""
import importlib.util
from pathlib import Path
import pytest
from rgbd_v3 import configuration
p=Path(configuration.__file__).parents[1]/'scripts/navigation_budget_contract.py'
spec=importlib.util.spec_from_file_location('v31_budget_contract',p)
budget=importlib.util.module_from_spec(spec);spec.loader.exec_module(budget)


def release(version='v31'):
    return dict(selected_version='rgbd-v3-circular-navigation-dev-'+version,
                multi_goal_budget_user_authorized=True,navigation_budget_contract=dict(budget.CONTRACT))


@pytest.mark.parametrize('version',['v30','v31','v99'])
def test_explicit_budget_survives_revision_change(version):
    assert budget.navigation_budget(release(version),[dict(id='single'),dict(id='transfer',warmup_required=True)])=={'single':120.,'transfer':240.}


@pytest.mark.parametrize('field,value',[('multi_goal_seconds',360.),('single_goal_seconds',240.),('startup_seconds',60.)])
def test_unapproved_budget_change_rejected(field,value):
    r=release();r['navigation_budget_contract'][field]=value
    with pytest.raises(ValueError):budget.navigation_budget(r,[dict(id='x',warmup_required=True)])


def test_contract_requires_user_authorization():
    r=release();r['multi_goal_budget_user_authorized']=False
    with pytest.raises(ValueError):budget.navigation_budget(r,[dict(id='x',warmup_required=True)])


def test_missing_contract_cannot_silently_fall_back_to_120():
    r=release();del r['navigation_budget_contract']
    with pytest.raises(ValueError):budget.navigation_budget(r,[dict(id='x',warmup_required=True)])


def fixture():
    r=release();cases=[dict(id='transfer',warmup_required=True)]
    plan=dict(revision=r['selected_version'],cases=['transfer'],native_seconds_limit=240.,startup_seconds_limit=45.)
    experiment=dict(revision=r['selected_version'],cases=['transfer'],native_seconds_limit=240.,native_case_seconds_limits={'transfer':240.})
    return r,cases,plan,experiment


def test_matching_plan_prepared_contract_pass():
    r,c,p,e=fixture();assert budget.verify_plan_budget(p,e,c,r)['case_seconds']=={'transfer':240.}


@pytest.mark.parametrize('field,value',[('native_seconds_limit',120.),('native_case_seconds_limits',{'transfer':120.}),('revision','old'),('cases',['wrong'])])
def test_prepared_mismatch_blocks_before_model_launch(field,value):
    r,c,p,e=fixture();e[field]=value
    with pytest.raises(ValueError):budget.verify_plan_budget(p,e,c,r)


def test_plan_mismatch_not_hidden_by_consistent_prepared_file():
    r,c,p,e=fixture();p['native_seconds_limit']=120.
    with pytest.raises(ValueError):budget.verify_plan_budget(p,e,c,r)


def test_authorized_240_job_timeline_does_not_stop_at_180():
    assert budget.session_end_time_code(21600.,240.,120.)==29400.
    assert budget.session_end_time_code(21600.,120.,120.)==21600.


@pytest.mark.parametrize('duration',[float('nan'),float('inf'),0.,-1.])
def test_invalid_timeline_duration_rejected(duration):
    with pytest.raises(ValueError):budget.session_end_time_code(21600.,duration,120.)
