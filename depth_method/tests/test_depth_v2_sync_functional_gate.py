"""The explicit functional scope must not silently forgive correctness failures."""
import copy
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('sync_functional_gate_runner',ROOT/'depth_method/scripts/run_nav3d_development.py')
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def suite(message=None,detail='',name=runner.TIMING_TEST,kind='failure'):
    root=ET.Element('testsuites');group=ET.SubElement(root,'testsuite')
    ET.SubElement(group,'testcase',name='mapping_correctness',classname='test_map')
    case=ET.SubElement(group,'testcase',name=name,classname='depth_method.tests.test_depth_v2_system')
    if message is not None:ET.SubElement(case,kind,message=message).text=detail
    return root


@pytest.mark.parametrize('message,detail',[
    ('AssertionError: assert (4 >= 10)','assert len(independent)>=10 and not independent[-1][\'lease_active\']'),
    ('assert 628.2713996618986 < 150.0',"assert client.diagnostics()['control_interval_p99_ms']<150."),
])
def test_known_timing_failure_retained_only_in_authorized_scope(message,detail):
    xml=suite(message,detail)
    default=runner.engineering_gate(xml,1,'all_checks')
    gate=runner.engineering_gate(xml,1,runner.SYNC_RAY_SCOPE)
    assert not default['functional_gate_passed']
    assert gate['functional_gate_passed'] and not gate['all_checks_passed']
    assert gate['failed']==1 and gate['passed']==1 and len(gate['nonblocking_failures'])==1
    assert not gate['real_time_accepted'] and not gate['control_timing_thresholds_changed']


@pytest.mark.parametrize('message,detail,name,kind',[
    ('assert not True','assert len(independent)>=10 and not independent[-1][\'lease_active\']',runner.TIMING_TEST,'failure'),
    ('assert False','assert np.allclose(last,[0.,0.])',runner.TIMING_TEST,'failure'),
    ('assert 629 < 150.0','control_interval_p99_ms','test_other_control_safety','failure'),
    ('assert 629 < 150.0','control_interval_p99_ms',runner.TIMING_TEST,'error'),
    ('assert 629 < 150.0','different_assertion',runner.TIMING_TEST,'failure'),
    ('TimeoutError: admission','client.submit',runner.TIMING_TEST,'failure'),
])
def test_other_failure_including_same_control_test_still_blocks(message,detail,name,kind):
    assert not runner.engineering_gate(suite(message,detail,name,kind),1,runner.SYNC_RAY_SCOPE)['functional_gate_passed']


def test_incomplete_skipped_or_extra_failure_suite_cannot_be_accepted():
    assert not runner.engineering_gate(ET.Element('testsuites'),0,runner.SYNC_RAY_SCOPE)['functional_gate_passed']
    xml=suite();ET.SubElement(xml.find('.//testcase'),'skipped')
    assert not runner.engineering_gate(xml,0,runner.SYNC_RAY_SCOPE)['functional_gate_passed']
    xml=suite('assert 629 < 150.0','control_interval_p99_ms')
    ET.SubElement(xml.find('.//testcase'),'failure',message='incorrect geometry')
    assert not runner.engineering_gate(xml,1,runner.SYNC_RAY_SCOPE)['functional_gate_passed']
    assert not runner.engineering_gate(suite(),2,runner.SYNC_RAY_SCOPE)['functional_gate_passed']
    assert runner.engineering_gate(suite(),0,'all_checks')['functional_gate_passed']


def scope_inputs():
    settings=runner.read(ROOT/'depth_method/config/femto_depth_v2_full_height_ray_v2.json')
    authorization=dict(scope=runner.SYNC_RAY_SCOPE,cases=list(runner.SYNC_RAY_CASES),
        candidate=settings['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    return dict(scope=runner.SYNC_RAY_SCOPE,names=list(runner.SYNC_RAY_CASES),duration=120.,
        settings=settings,register_experiment=False,authorization=authorization)


def test_authorized_scope_requires_two_fixed_synchronous_cases():
    runner.validate_functional_scope(**scope_inputs())
    variants=[]
    for key,value in [('authorization',None),('names',[runner.SYNC_RAY_CASES[0]]),
            ('names',[runner.SYNC_RAY_CASES[0],'another_case']),('duration',121.),('register_experiment',True)]:
        v=scope_inputs();v[key]=value;variants.append(v)
    for key,value in [('real_time_accepted',True),('attempts_per_case',2),('duration_s',121)]:
        v=scope_inputs();v['authorization'][key]=value;variants.append(v)
    v=scope_inputs();v['settings']['depth_v2']['system']={'enabled':True};variants.append(v)
    v=scope_inputs();v['settings']['revision']='other_revision';variants.append(v)
    v=scope_inputs();v['settings']['depth_v2']['full_height_map']['free_rule']='unknown_is_free';variants.append(v)
    for v in variants:
        with pytest.raises(ValueError):runner.validate_functional_scope(**v)


def test_explicit_staged_revision_keeps_the_same_two_case_functional_boundary():
    v=scope_inputs()
    v['settings']=runner.read(ROOT/'depth_method/config/femto_depth_v2_staged_approach_v1.json')
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)
    v['authorization']['candidate']=v['settings']['revision']
    runner.validate_functional_scope(**v)
    v['names'].append('unrequested_case')
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)


@pytest.mark.parametrize('moving,stopped,count,allowed',[
    ("[(1., (0.06, 0.0), 'current')]","[(2., (0.0, 0.0), 'expired')]",7,True),
    ('[]',"[(2., (0.0, 0.0), 'expired')]",7,False),
    ("[(1., (0.06, 0.0), 'current')]",'[]',7,False),
    ("[(1., (0.06, 0.0), 'current')]","[(2., (0.0, 0.0), 'expired')]",12,False),
])
def test_unused_component_tick_count_never_masks_missing_motion_or_stop(moving,stopped,count,allowed):
    xml=suite(f'AssertionError: assert ({moving} and {stopped} and {count} >= 10)',
        'assert moving and stopped and len(ticks)>=10',
        name='test_independent_control_process_expires_when_producer_stalls')
    xml.findall('.//testcase')[-1].set('classname','depth_method.tests.test_depth_v2_runtime')
    assert runner.engineering_gate(xml,1,runner.SYNC_RAY_SCOPE)['functional_gate_passed']==allowed
    assert not runner.engineering_gate(xml,1,'all_checks')['functional_gate_passed']


def test_only_the_changed_fridge_case_can_be_selected_as_a_staged_v2_subset():
    v=scope_inputs();v['settings']=runner.read(ROOT/'depth_method/config/femto_depth_v2_staged_approach_v2.json')
    v['names']=[runner.SYNC_RAY_CASES[1]]
    v['authorization'].update(candidate=v['settings']['revision'],cases=list(v['names']))
    runner.validate_functional_scope(**v)
    v['names']=[runner.SYNC_RAY_CASES[0]];v['authorization']['cases']=list(v['names'])
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)


def batch_scope_inputs():
    v=scope_inputs()
    v.update(scope=runner.SYNC_STAGED_BATCH_SCOPE,names=list(runner.SYNC_STAGED_BATCH_CASES),
        settings=runner.read(ROOT/'depth_method/config/femto_depth_v2_staged_approach_v2.json'))
    v['authorization'].update(scope=v['scope'],cases=list(v['names']),candidate=v['settings']['revision'])
    return v


def test_eight_case_scope_is_explicit_and_does_not_expand_old_authorization():
    v=batch_scope_inputs();runner.validate_functional_scope(**v)
    v['scope']=runner.SYNC_RAY_SCOPE;v['authorization']['scope']=v['scope']
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)
    v=batch_scope_inputs();v['authorization']=scope_inputs()['authorization']
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)


@pytest.mark.parametrize('change',[
    'missing_case','duplicate_case','unknown_case','old_revision','realtime',
    'independent_control','duration','retry','register','free_rule','missing_receipt',
])
def test_batch_scope_rejects_changed_execution_contract(change):
    v=batch_scope_inputs()
    if change=='missing_case':v['names'].pop();v['authorization']['cases']=list(v['names'])
    elif change=='duplicate_case':v['names'][-1]=v['names'][0];v['authorization']['cases']=list(v['names'])
    elif change=='unknown_case':v['names'][-1]='unrequested_case';v['authorization']['cases']=list(v['names'])
    elif change=='old_revision':v['settings']['revision']='rgbd-v2-staged-approach-dev-v1';v['authorization']['candidate']=v['settings']['revision']
    elif change=='realtime':v['authorization']['real_time_accepted']=True
    elif change=='independent_control':v['settings']['depth_v2']['system']={'enabled':True}
    elif change=='duration':v['duration']=121.;v['authorization']['duration_s']=121.
    elif change=='retry':v['authorization']['attempts_per_case']=2
    elif change=='register':v['register_experiment']=True
    elif change=='free_rule':v['settings']['depth_v2']['full_height_map']['free_rule']='unknown_is_free'
    elif change=='missing_receipt':v['authorization']=None
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)


def test_batch_gate_retains_timing_failure_and_blocks_correctness_failure():
    xml=suite('assert 415.17 < 150.0',"assert client.diagnostics()['control_interval_p99_ms']<150.")
    gate=runner.engineering_gate(xml,1,runner.SYNC_STAGED_BATCH_SCOPE)
    assert gate['functional_gate_passed'] and gate['failed']==1 and not gate['real_time_accepted']
    assert not runner.engineering_gate(xml,1,'all_checks')['functional_gate_passed']
    ET.SubElement(xml.findall('.//testcase')[0],'failure',message='unsafe swept volume').text='assert collision_free'
    assert not runner.engineering_gate(xml,1,runner.SYNC_STAGED_BATCH_SCOPE)['functional_gate_passed']
