"""Use the existing complete-suite partition only for paused-physics simulation.

The unchanged subprocess checks still execute and retain their original failure
records. They are not a hardware or realtime pass. No navigation check is removed.
"""
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET


def qualify(gate,xml,expected,config):
    settings=config.get('development',{}).get('stage2_navigation',config)
    required=dict(mode='single_control_loop',independent_control_process=False,
        inference_pauses_physics=True,hardware_connected=False)
    if settings.get('synchronous_execution')!=required or settings.get('depth_v2',{}).get('system',{}).get('enabled',False):
        raise ValueError('Qualification is restricted to paused-physics single-owner simulation')
    path=Path(__file__).parents[1]/'scripts/synchronous_navigation_gate.py'
    spec=importlib.util.spec_from_file_location('complete_simulation_partition',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    computed=module.partition(ET.parse(xml).getroot(),gate['pytest_returncode'],expected)
    for key,value in computed.items():
        if key not in gate or gate[key]!=value:raise ValueError('Complete gate and original XML disagree: '+key)
    if not(computed['all_tests_executed'] and computed['synchronous_checks_passed'] and
        computed['functional_gate_passed'] and not computed['skipped'] and not computed['blocking_failures']):
        raise ValueError('All original applicable synchronous-navigation checks must pass')
    return dict(passed=True,scope='paused_physics_single_control_loop_simulation_only',
        total_executed=computed['total'],all_checks_passed=computed['all_checks_passed'],
        applicable_passed=computed['applicable_passed'],applicable_total=computed['applicable_total'],
        separate_control_results=computed['separate_control_results'],
        source_timestamps_and_motion_certificates_unchanged=True,
        real_time_accepted=False,hardware_accepted=False,tests_skipped=0,
        reason='Existing architecture excludes independent control modules at runtime; connect its original suite partition to simulation admission')
