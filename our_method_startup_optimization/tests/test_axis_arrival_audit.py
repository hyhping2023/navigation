"""Independent saved-scan arrival checks reject stale or unverifiable evidence."""
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from rgbnav.contracts import load_config

spec=importlib.util.spec_from_file_location('axis_arrival_checks',Path(__file__).parents[1]/'scripts/axis_arrival_checks.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def replay(tmp_path):
    c=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    mask=np.ones((480,640),bool);transform=np.eye(4);transform[0,3]=.5
    points=np.column_stack((np.full(70,.3),np.linspace(-.18,.18,70),np.zeros(70)))
    rows=[dict(time_s=0.,target_state=dict(confirmed=True))]
    for frame,t in ((10,1.),(13,1.3)):
        np.savez(tmp_path/f'frame_{frame:06d}.npz',map_from_base=transform,lidar_points=points,lidar_time_s=t,mask=mask)
        row=dict(frame=frame,time_s=t,tracked=True,detection_ran=True,detection_count=1,
            tracked_target_mask_count=1,semantic_detection_count=0,command_vw=[0.,0.],
            target_state=dict(confirmed=True,visual_last_seen_s=t,visual_association='causal_visual_prompt_track',
                semantic_tracking_seed_time_s=0.,verified_front_anchor=dict(center_xy=[1.,0.],normal_xy=[-1.,0.],geometry_ready=True)),
            mapping_state=dict(laser_pose_matching=dict(accepted=True,inliers=300,rmse_m=.005,condition=2.)),
            controller_state=dict(goal_role='precision',docking_goal_refined=True,selected_standoff_m=.5,
                arrival_geometry_source='verified_RGB_axis_current_C1_and_fresh_SAM',safety_previous_velocity_vw=[0.,0.],
                station_detection_times_s=[1.,1.3],station_detection_counts=[1,1]))
        rows.append(row)
    return c,rows


def test_arrival_recomputed_from_two_measured_scans_and_fresh_images(tmp_path):
    c,rows=replay(tmp_path);valid,records=module.check_axis_arrival(rows[-1],rows,tmp_path,c)
    assert valid and len(records)==2 and all(r['measured_laser_geometry_valid'] for r in records)


@pytest.mark.parametrize('corruption',['stale_image','unconfirmed_seed','bad_icp','moving_robot','only_one_image','wrong_distance'])
def test_arrival_audit_rejects_invalid_support(tmp_path,corruption):
    c,rows=replay(tmp_path)
    if corruption=='stale_image':rows[1]['target_state']['visual_last_seen_s']=0.
    if corruption=='unconfirmed_seed':rows[0]['target_state']['confirmed']=False
    if corruption=='bad_icp':rows[1]['mapping_state']['laser_pose_matching']['inliers']=10
    if corruption=='moving_robot':rows[1]['controller_state']['safety_previous_velocity_vw']=[.1,0.]
    if corruption=='only_one_image':rows[-1]['controller_state']['station_detection_counts']=[0,1]
    if corruption=='wrong_distance':rows[-1]['controller_state']['selected_standoff_m']=.8
    valid,_=module.check_axis_arrival(rows[-1],rows,tmp_path,c)
    assert not valid
