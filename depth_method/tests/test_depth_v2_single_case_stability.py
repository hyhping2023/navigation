"""A stability observation must not expand navigation or timing authority."""
from pathlib import Path
import importlib.util,copy,xml.etree.ElementTree as ET
import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('door_stability_gate',ROOT/'depth_method/scripts/run_nav3d_development.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def inputs():
    settings=runner.read(ROOT/'depth_method/config/femto_depth_v2_staged_recovery_v14.json')
    auth=dict(scope=runner.SYNC_DOOR_STABILITY_SCOPE,cases=['door_cold_start_09'],
        candidate=settings['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False,
        predeclared_trials=3,trial_index=1,automatic_retry=False,
        user_requested_single_case_stability=True,algorithm_changes_before_results=False,
        allow_unused_control_timing_rejections=True)
    return dict(scope=auth['scope'],names=list(auth['cases']),duration=120.,settings=settings,
        register_experiment=False,authorization=auth)


@pytest.mark.parametrize('index',[1,2,3])
def test_three_predeclared_individual_trials_have_the_same_single_case_boundary(index):
    v=inputs();v['authorization']['trial_index']=index;runner.validate_functional_scope(**v)


@pytest.mark.parametrize('change',[
    'other_case','extra_case','duplicate','old_two_case_scope','new_revision','extra_trial','zero_trial',
    'boolean_trial','more_trials','retry','algorithm_change','no_user_request','realtime',
    'duration','register','independent_control','free_rule','missing_authorization','no_timing_rejection_approval'])
def test_single_case_stability_cannot_expand_authority(change):
    v=inputs();a=v['authorization']
    if change=='other_case':v['names']=['station_transfer_continuous_session_09'];a['cases']=v['names']
    elif change=='extra_case':v['names'].append('station_transfer_continuous_session_09');a['cases']=v['names']
    elif change=='duplicate':v['names']*=2;a['cases']=v['names']
    elif change=='old_two_case_scope':v['scope']=runner.SYNC_SINK_SCOPE;a['scope']=v['scope']
    elif change=='new_revision':v['settings']['revision']='rgbd-v2-staged-recovery-dev-v19';a['candidate']=v['settings']['revision']
    elif change=='extra_trial':a['trial_index']=4
    elif change=='zero_trial':a['trial_index']=0
    elif change=='boolean_trial':a['trial_index']=True
    elif change=='more_trials':a['predeclared_trials']=4
    elif change=='retry':a['attempts_per_case']=2;a['automatic_retry']=True
    elif change=='algorithm_change':a['algorithm_changes_before_results']=True
    elif change=='no_user_request':a['user_requested_single_case_stability']=False
    elif change=='realtime':a['real_time_accepted']=True
    elif change=='duration':v['duration']=121.;a['duration_s']=121
    elif change=='register':v['register_experiment']=True
    elif change=='independent_control':v['settings']['depth_v2']['system']={'enabled':True}
    elif change=='free_rule':v['settings']['depth_v2']['full_height_map']['free_rule']='unknown_is_free'
    elif change=='missing_authorization':v['authorization']=None
    elif change=='no_timing_rejection_approval':a['allow_unused_control_timing_rejections']=False
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)


def timing_suite(correctness_failure=False):
    root=ET.Element('testsuites');s=ET.SubElement(root,'testsuite')
    for message,detail,name,classname in [
        ('AssertionError: assert (7 >= 10)','assert len(independent)>=10',runner.TIMING_TEST,'depth_method.tests.test_depth_v2_system'),
        ("AssertionError: assert ([(1., (0.06, 0.0), 'current')] and [(2., (0.0, 0.0), 'expired')] and 7 >= 10)",
         'assert moving and stopped and len(ticks)>=10','test_independent_control_process_expires_when_producer_stalls','depth_method.tests.test_depth_v2_runtime')]:
        case=ET.SubElement(s,'testcase',name=name,classname=classname)
        ET.SubElement(case,'failure',message=message).text=detail
    if correctness_failure:
        case=ET.SubElement(s,'testcase',name='obstacle_veto',classname='test_map')
        ET.SubElement(case,'failure',message='unsafe path').text='assert occupied_is_blocked'
    return root


def test_stability_scope_retains_existing_timing_failures_without_accepting_realtime():
    gate=runner.engineering_gate(timing_suite(),1,runner.SYNC_DOOR_STABILITY_SCOPE)
    assert gate['functional_gate_passed'] and not gate['all_checks_passed']
    assert gate['failed']==2 and len(gate['nonblocking_failures'])==2
    assert not gate['real_time_accepted'] and not gate['control_timing_thresholds_changed']
    assert not runner.engineering_gate(timing_suite(),1,'all_checks')['functional_gate_passed']


def test_any_correctness_failure_still_blocks_the_stability_experiment():
    assert not runner.engineering_gate(timing_suite(True),1,runner.SYNC_DOOR_STABILITY_SCOPE)['functional_gate_passed']
