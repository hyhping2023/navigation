"""Execution fields and rejection diagnostics survive bounded hot telemetry."""
import copy
import json
from rgbd_v2.telemetry import compact_volume_proofs


def successful_proof():
    return dict(valid=True,volume_only=True,free_voxel_written=False,
                qualification='complete_fixed_spatial_tile_cover',tile_count=200,
                tiles=[dict(proof_vertices_m=[[float(i),0.,.02]]*8,witnesses=[1,2]) for i in range(200)])


def test_compacting_proofs_preserves_execution_fields_without_mutating_policy_state():
    original=dict(epoch='same',observation_sequence=19,command_vw=[.06,.2],all_early_brakes_certified=True,
        valid_for_s=.2,goal=dict(free_proof=successful_proof()))
    before=copy.deepcopy(original);packet=compact_volume_proofs(original)
    assert original==before
    assert all(packet[k]==original[k] for k in ['epoch','observation_sequence','command_vw','all_early_brakes_certified','valid_for_s'])
    assert packet['goal']['free_proof']['valid'] and packet['goal']['free_proof']['tile_count']==200
    assert packet['goal']['free_proof']['detailed_volume_proof_omitted_from_telemetry']


def test_missing_volume_and_real_obstacle_diagnostics_remain_complete():
    value=dict(valid=False,reason='unknown',missing_xyz=[[.3,0,.02]],occupied_xyz=[[.4,.2,.15]],
        unproved_vertices_m=[[.3,0,.02]],free_proof=successful_proof())
    result=compact_volume_proofs(value)
    assert all(result[k]==value[k] for k in ['valid','reason','missing_xyz','occupied_xyz','unproved_vertices_m'])


def test_unproved_children_cannot_be_turned_into_a_successful_summary():
    value=dict(valid=False,volume_only=True,free_voxel_written=False,children=[dict(valid=False,pending=True)])
    assert compact_volume_proofs(value)==value


def test_repeated_successful_proof_payload_is_small_after_certification():
    packet=dict(candidates=[dict(free_proof=successful_proof()) for _ in range(40)])
    before=len(json.dumps(packet));after=len(json.dumps(compact_volume_proofs(packet)))
    assert after<before/20 and after<20000
