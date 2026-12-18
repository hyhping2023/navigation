import copy,xml.etree.ElementTree as ET
from pathlib import Path
import importlib.util
import pytest
from rgbd_v4.simulated_admission import qualify


def inputs(tmp_path):
    root=ET.Element('testsuite');names=[('depth_method.tests.test_synchronous_control','test_native_lease'),('depth_method.tests.test_depth_v2_system','test_control_process_ticks_and_expires_during_a_blocked_driver')]
    for classname,name in names:
        c=ET.SubElement(root,'testcase',classname=classname,name=name)
        if name.startswith('test_control_process'):ET.SubElement(c,'failure',message='7 >= 10').text='original wall clock assertion'
    xml=tmp_path/'engineering.xml';ET.ElementTree(root).write(xml)
    import rgbd_v4.simulated_admission as admission
    p=Path(admission.__file__).parents[1]/'scripts/synchronous_navigation_gate.py';s=importlib.util.spec_from_file_location('partition_test',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    gate=m.partition(root,1,names)
    cfg=dict(synchronous_execution=dict(mode='single_control_loop',independent_control_process=False,inference_pauses_physics=True,hardware_connected=False))
    return gate,xml,names,cfg,m


def test_original_background_failure_is_retained_without_false_all_passed(tmp_path):
    g,x,n,c,m=inputs(tmp_path);q=qualify(g,x,n,c)
    assert q['passed'] and not q['all_checks_passed'] and q['applicable_passed']==1
    assert not q['separate_control_results'][0]['passed'] and not q['real_time_accepted']


def test_a_navigation_failure_still_blocks_simulation(tmp_path):
    g,x,n,c,m=inputs(tmp_path);root=ET.parse(x).getroot();ET.SubElement(root[0],'failure',message='body certificate failed');ET.ElementTree(root).write(x);g=m.partition(root,1,n)
    with pytest.raises(ValueError):qualify(g,x,n,c)


def test_missing_original_case_cannot_qualify(tmp_path):
    g,x,n,c,m=inputs(tmp_path)
    with pytest.raises(ValueError):qualify(g,x,n+[('missing','test_required')],c)


def test_a_forged_pass_flag_disagrees_with_original_xml(tmp_path):
    g,x,n,c,m=inputs(tmp_path);g['all_checks_passed']=True
    with pytest.raises(ValueError):qualify(g,x,n,c)


@pytest.mark.parametrize('field,value',[('hardware_connected',True),('inference_pauses_physics',False),('independent_control_process',True)])
def test_non_simulation_configuration_cannot_use_qualification(tmp_path,field,value):
    g,x,n,c,m=inputs(tmp_path);c['synchronous_execution'][field]=value
    with pytest.raises(ValueError):qualify(g,x,n,c)
