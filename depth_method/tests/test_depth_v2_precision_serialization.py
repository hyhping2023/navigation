"""Exercise the real checker certificate through both native recording paths."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_nav3d_recording import save_map_snapshot
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker
from test_depth_v2_precision_reference import commit

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v11.json'

def test_real_current_checker_certificate_serializes_in_a_packet_and_map_snapshot(tmp_path):
    c,t,o,e,reference,unused,goal,assessment=commit()
    grid=FullHeightMap(c);grid.time=3.;grid.revision=25;grid.evidence_revision=25
    grid.free_at[:]=3.;grid.occupied[:]=False
    checker=FullHeightChecker(grid,c['development']['stage2_navigation']['depth_v2'])
    raw=checker.assess(goal)
    assert raw['valid'] and any(isinstance(value,np.ndarray) for value in raw.values())
    assessment,chosen=reference.assess(t,checker)
    packet=dict(action_goal_assessment=assessment,depth_v2=dict(precision_goal_reference=reference.last))
    parsed=json.loads(json.dumps(packet))
    assert parsed['action_goal_assessment']['missing_volume']['map_revision']==25
    t.goal=lambda:reference.goal(t.slam)
    policy=SimpleNamespace(grid=grid,target=t,category='sink',checker=checker,
        odometry=SimpleNamespace(pose=np.zeros(3),diagnostics=lambda:{}),
        route=None,route_goal=None,goal_assessment=assessment,blocker=None,
        docking_candidates=SimpleNamespace(last=[assessment]),settings=c['development']['stage2_navigation'])
    out=tmp_path/'map.npz';save_map_snapshot(policy,out,30)
    with np.load(out,allow_pickle=False) as z:
        exported=json.loads(str(z['goal_assessment_json']))
        assert exported['missing_volume']['map_revision']==25
        assert np.allclose(exported['goal_se2'],chosen)

@pytest.mark.parametrize('summary,accepted',[
    (dict(expected=2,completed=2,events=[dict(outcome='nav3d_no_certified_progress')]),True),
    (dict(expected=2,completed=0,events=[dict(infrastructure_failure={'error':'serialize'})]),False),
    (dict(expected=2,completed=1,events=[]),False),
    (dict(expected=2,completed=2,events=[dict(infrastructure_failure={'error':'serialize'})]),False)])
def test_batch_completion_means_complete_cases_and_never_hides_infrastructure_failure(summary,accepted):
    from test_depth_v2_sync_functional_gate import runner
    if accepted:runner.require_completed_native_batch(summary)
    else:
        with pytest.raises(RuntimeError):runner.require_completed_native_batch(summary)

def test_serialization_revision_preserves_all_v10_algorithm_parameters():
    old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v10.json').read_text())
    current=json.loads(PROFILE.read_text())
    old.pop('revision');current.pop('revision')
    assert old==current

@pytest.mark.parametrize('kind,allowed',[('shortened',True),('count_not_below_threshold',False),
    ('no_stopped_zero',False),('different_assertion',False)])
def test_existing_count_scope_handles_pytest_abbreviation_without_allowing_other_failures(kind,allowed):
    import xml.etree.ElementTree as ET
    from test_depth_v2_sync_functional_gate import runner
    message="AssertionError: assert ([(1.0, (0.06, 0.0), 'current', 1.2, (0, 1))] and [(1.5, (0.0, 0.0), 'expired', 1.5, (0, 1)), ...] and 9 >= 10)"
    detail='> assert moving and stopped and len(ticks)>=10'
    if kind=='count_not_below_threshold':message=message.replace('9 >= 10','10 >= 10')
    elif kind=='no_stopped_zero':message=message.replace('(0.0, 0.0)','(0.03, 0.0)')
    elif kind=='different_assertion':detail='> assert route["complete"]'
    xml=ET.Element('testsuites');suite=ET.SubElement(xml,'testsuite',tests='1')
    case=ET.SubElement(suite,'testcase',name='test_independent_control_process_expires_when_producer_stalls',
        classname='depth_method.tests.test_depth_v2_runtime')
    ET.SubElement(case,'failure',message=message).text=detail
    gate=runner.engineering_gate(xml,1,runner.SYNC_SINK_SCOPE)
    assert gate['functional_gate_passed']==allowed and gate['failed']==1 and not gate['all_checks_passed']
    assert not gate['real_time_accepted']
    assert not runner.engineering_gate(xml,1,'all_checks')['functional_gate_passed']
