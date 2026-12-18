"""Execution-mode removal must never forgive a navigation safety failure."""
import copy
import importlib.util
from pathlib import Path
import sys
import types
import xml.etree.ElementTree as ET

import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev import synchronous_execution as execution

ROOT=Path(__file__).resolve().parents[2]
SCRIPTS=ROOT/'depth_method/scripts'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
gate=module('single_control_gate',SCRIPTS/'synchronous_navigation_gate.py')


@pytest.fixture
def config(monkeypatch):
    for name in execution.REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(ROOT/'depth_method/config/femto_depth_v2_sync_navigation_v1.json')


def test_explicit_mode_retains_original_control_and_motion_limits(config):
    result=execution.validate(config)
    assert result['independent_control_process'] is False and not result['real_time_accepted']
    parent=load_nav3d(ROOT/'depth_method/config/femto_depth_v2_semantic_inspection_v1.json')
    nav=config['development']['stage2_navigation'];original=parent['development']['stage2_navigation']
    compare=copy.deepcopy(nav);compare.pop('synchronous_execution');compare['revision']=original['revision']
    assert compare==original
    assert config['execution']==parent['execution']


@pytest.mark.parametrize('value',[True,None,0])
def test_independent_system_configuration_rejected(config,value):
    config['development']['stage2_navigation']['depth_v2'].setdefault('system',{})['enabled']=value
    with pytest.raises(ValueError):execution.validate(config)


@pytest.mark.parametrize('key,value',[
    ('independent_control_process',True),('inference_pauses_physics',False),
    ('hardware_connected',True),('mode','asynchronous'),('unknown_extra_field',True),
])
def test_changed_execution_contract_rejected(config,key,value):
    config['development']['stage2_navigation']['synchronous_execution'][key]=value
    with pytest.raises(ValueError):execution.validate(config)


@pytest.mark.parametrize('name',execution.REMOVED_MODULES)
def test_loading_removed_runtime_is_rejected(config,monkeypatch,name):
    monkeypatch.setitem(sys.modules,name,types.ModuleType(name))
    with pytest.raises(RuntimeError):execution.validate(config)


def test_native_snapshot_removes_control_process_and_has_no_async_branch():
    launcher=module('single_control_launcher',SCRIPTS/'launch_femto_nav3d.py')
    paths=launcher.native_snapshot_paths(ROOT)
    assert not {'control_process.py','native_loop.py','runtime.py','serve_depth_v2_control.py','serve_depth_v2_system.py'}.intersection(p.name for p in paths)
    assert any(p.name=='synchronous_execution.py'for p in paths)
    native=(SCRIPTS/'run_femto_nav3d_native.py').read_text()
    assert 'run_system_native'not in native and 'ControlProcessClient'not in native
    assert native.index('control_contract=validate_synchronous_execution(config)')<native.index('receiver=FemtoReceiver(config,policy.epoch)')
    assert 'applied=receiver.tick(t,'in native and 'robot.set_dof_velocity_targets' in native


def suite():
    root=ET.Element('testsuites');group=ET.SubElement(root,'testsuite')
    ET.SubElement(group,'testcase',classname='depth_method.tests.test_navigation',name='test_body_and_brakes')
    for filename,name in sorted(gate.SEPARATE_CONTROL_TESTS):
        ET.SubElement(group,'testcase',classname='depth_method.tests.'+filename,name=name)
    return root


def expected(xml):return [gate.identity(c)for c in xml.findall('.//testcase')]


def test_complete_sync_checks_pass_with_failed_separate_control_audit():
    xml=suite();required=expected(xml)
    for c in xml.findall('.//testcase')[1:]:ET.SubElement(c,'failure',message='original independent control assertion')
    result=gate.partition(xml,1,required)
    assert result['synchronous_checks_passed']and not result['all_checks_passed']
    assert result['applicable_passed']==result['applicable_total']==1
    assert len(result['separate_control_results'])==4 and not result['real_time_accepted']


@pytest.mark.parametrize('kind',['failure','error','skipped'])
def test_navigation_failure_or_skip_always_blocks(kind):
    xml=suite();required=expected(xml);ET.SubElement(xml.findall('.//testcase')[0],kind,message='body, lease, localization or brake refusal')
    assert not gate.partition(xml,1,required)['synchronous_checks_passed']


@pytest.mark.parametrize('change',['missing','extra','duplicate','fatal_exit','empty'])
def test_incomplete_changed_or_crashed_suite_cannot_pass(change):
    xml=suite();required=expected(xml);code=0;group=xml.find('testsuite')
    if change=='missing':group.remove(group[0])
    elif change=='extra':ET.SubElement(group,'testcase',classname='foreign',name='unknown')
    elif change=='duplicate':group.append(copy.deepcopy(group[0]))
    elif change=='fatal_exit':code=2
    elif change=='empty':xml=ET.Element('testsuites')
    assert not gate.partition(xml,code,required)['synchronous_checks_passed']


def test_independent_pure_lease_safety_is_still_required():
    xml=suite();group=xml.find('testsuite')
    c=ET.SubElement(group,'testcase',classname='depth_method.tests.test_depth_v2_system',name='test_late_control_wakeup_invalidates_live_lease_without_refreshing_capture')
    required=expected(xml);ET.SubElement(c,'failure',message='stale motion certificate')
    assert not gate.partition(xml,1,required)['synchronous_checks_passed']


def test_all_passed_receipt_still_does_not_accept_real_time():
    xml=suite();result=gate.partition(xml,0,expected(xml))
    assert result['all_checks_passed']and result['synchronous_checks_passed']
    assert not result['real_time_accepted']and result['independent_control_used_by_candidate']is False
