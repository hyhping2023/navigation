"""Compact successful proof trees in telemetry after motion certification.

Raw RGB-D, poses, source budgets and frozen checkers remain replay inputs.
This copies packet diagnostics and never changes the policy's proof objects.
"""


def compact_volume_proofs(value):
    if isinstance(value,dict):
        if (value.get('valid') is True and value.get('volume_only') is True and
                value.get('free_voxel_written') is False and ('tiles' in value or 'children' in value)):
            result={k:v for k,v in value.items() if k not in ('tiles','children')}
            result['detailed_volume_proof_omitted_from_telemetry']=True
            result['proof_replay_inputs']='archived_causal_RGBD_poses_budgets_and_frozen_checker'
            result['omitted_proof_children']=len(value.get('tiles',value.get('children',[])))
            return result
        return {key:compact_volume_proofs(item) for key,item in value.items()}
    if isinstance(value,list):return [compact_volume_proofs(item) for item in value]
    if isinstance(value,tuple):return tuple(compact_volume_proofs(item) for item in value)
    return value
