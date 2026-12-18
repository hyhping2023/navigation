"""Explicit stopped-observation revalidation of one VLM proposal.

Admission is an interface decision only, never a physical motion permission.
The runtime still needs a separate complete-body and actuator lease check.
"""
import math


def admit_proposal(proposal,source,current,*,source_time_s,now_s,pose_delta_m,yaw_delta_rad,
                   stopped,pose_consistent,target_valid,geometry_supported):
    if proposal.get("observation_id")!=source.observation_id:return False,"source_observation_mismatch"
    if any(getattr(source,k)!=getattr(current,k) for k in ["episode_id","goal_id","goal_epoch"]):return False,"goal_or_episode_changed"
    if current.observation_id<=source.observation_id or current.map_version<source.map_version:return False,"revalidation_not_new"
    if not all(math.isfinite(v) for v in [source_time_s,now_s,pose_delta_m,yaw_delta_rad]) or source_time_s<0 or now_s<source_time_s:return False,"invalid_revalidation_time"
    if now_s-source_time_s>.25+1e-8:return False,"proposal_observation_expired"
    if not stopped or abs(pose_delta_m)>.002 or abs(yaw_delta_rad)>.003:return False,"robot_changed_during_decision"
    if not pose_consistent:return False,"pose_consistency_invalid"
    if proposal.get("skill") not in {"translate","rotate","observe","stop","mark_arrived"}:return False,"unsupported_proposal"
    if proposal.get("skill") in {"translate","rotate"}:
        if not target_valid:return False,"target_relative_state_invalid"
        if not geometry_supported:return False,"complete_body_volume_unproven"
    if proposal.get("skill")=="mark_arrived" or proposal.get("arrival_claim") is not False:return False,"arrival_not_verified_in_probe"
    return True,"revalidated_proposal_only"
