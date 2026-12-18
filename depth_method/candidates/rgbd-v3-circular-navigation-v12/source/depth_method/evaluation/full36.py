"""Evaluate native terminal poses against independent station-front planes."""
import math
import numpy as np


def score_surface(pose,definition,boxes,outcome,contacts):
    pose=np.asarray(pose);normal=np.asarray(definition['normal']);surface=np.asarray(definition['surface_xy'])
    tangent=np.array([-normal[1],normal[0]])
    yaw=math.atan2(-normal[1],-normal[0]);cs,sn=math.cos(pose[2]),math.sin(pose[2])
    rotation=np.array([[cs,-sn],[sn,cs]]);corners=[]
    for box in boxes:
        corners.extend((np.asarray(box['center'])[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*np.asarray(box['size'])[:2]/2)@rotation.T+pose[:2])
    gap=float(np.min((np.asarray(corners)-surface)@normal))
    lateral=abs(float((pose[:2]-surface)@tangent))
    error=abs(math.atan2(math.sin(pose[2]-yaw),math.cos(pose[2]-yaw)))
    goal=surface+normal*(.2775+.12)
    arrived=outcome=='arrived_rgbd_confirmed' and not contacts
    return dict(scoring_protocol='full36_close_v3_surface_gap_and_3deg',category=definition['category'],
        GT_position_error_m=float(np.linalg.norm(pose[:2]-goal)),GT_yaw_error_rad=error,
        GT_end_xy=pose[:2].tolist(),reference_xy=goal.tolist(),reference_yaw=yaw,
        GT_nearest_body_front_gap_m=gap,GT_lateral_error_m=lateral,
        strict_success=bool(arrived and .075<=gap<=.18 and lateral<=.08 and error<=math.radians(3)),
        practical_success=bool(arrived and .05<=gap<=.25 and lateral<=.15 and error<=.20),
        only_used_after_policy_execution=True)


def task_score(final_score,source_legs,continuous):
    result=dict(final_score)
    source_complete=not continuous or bool(source_legs)
    result.update(final_leg_strict_success=final_score['strict_success'],
        final_leg_practical_success=final_score['practical_success'],source_completed=source_complete,
        strict_success=bool(source_complete and final_score['strict_success'] and all(s['evaluation']['strict_success'] for s in source_legs)),
        practical_success=bool(source_complete and final_score['practical_success'] and all(s['evaluation']['practical_success'] for s in source_legs)))
    return result
