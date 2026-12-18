"""Complete async masks remain auditable after the close view clips the object."""
from pathlib import Path
import copy
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera
from scripts import axis_arrival_checks,axis_arrival_checks_ledger


def replay(tmp_path):
    cfg=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    points=np.column_stack((np.full(70,.3),np.linspace(-.18,.18,70),np.zeros(70)))
    full=np.zeros((480,640),bool);full[180:300,280:360]=True
    clipped=np.zeros((480,640),bool);clipped[180:300,:180]=True
    rows=[];source_camera=None
    for frame,stamp in ((5,.5),(6,.6),(7,.7),(10,1.),(13,1.3)):
        base=np.eye(4);base[0,3]=.5
        if stamp==.7:base[1,3]=.05
        if stamp==.6:source_camera=base@base_from_camera(cfg['camera'])
        mask=clipped if stamp>=1. else full
        v,u=np.nonzero(mask)
        visual_stamp=.6 if stamp==.7 else stamp
        row=dict(frame=frame,time_s=stamp,tracked=True,detection_ran=stamp>=1.,detection_count=1,
            semantic_detection_count=1,tracked_target_mask_count=0,command_vw=[0.,0.],
            target_state=dict(confirmed=True,visual_last_seen_s=visual_stamp,
                last_seen_age_s=stamp-visual_stamp,visual_association='depth_associated_RGB',
                visual_horizontal_complete=stamp==.7,segmentation_centroid_uv=[float(u.mean()),float(v.mean())],
                verified_front_anchor=dict(center_xy=[1.,.07],normal_xy=[-1.,0.],geometry_ready=True)),
            mapping_state=dict(laser_pose_matching=dict(accepted=True,inliers=300,rmse_m=.005,condition=2.)),
            controller_state=dict(goal_role='precision',docking_goal_refined=True,selected_standoff_m=.5,
                semantic_goal_region_captured=True,parking_goal=True,plan_id=1,
                arrival_geometry_source='verified_RGB_axis_current_C1_and_fresh_SAM',
                safety_previous_velocity_vw=[0.,0.],station_detection_times_s=[1.,1.3],station_detection_counts=[1,1],
                laser_front_confirmation=dict(center_xy=[123.,456.])))
        arrays=dict(map_from_base=base,lidar_points=points,lidar_time_s=stamp,
            mask=mask if stamp>=1. else np.zeros_like(mask),source_visual_valid=stamp>=.7)
        if stamp>=.7:
            arrays.update(source_visual_mask=mask,source_visual_time_s=visual_stamp,
                source_visual_camera=source_camera if stamp==.7 else base@base_from_camera(cfg['camera']))
        np.savez(tmp_path/f'frame_{frame:06d}.npz',**arrays);rows.append(row)
    return cfg,rows


def test_original_async_source_reconstructs_persistent_center_after_mask_clipping(tmp_path):
    cfg,rows=replay(tmp_path)
    assert not axis_arrival_checks.check_axis_arrival(rows[-1],rows,tmp_path,cfg)[0]
    valid,records=axis_arrival_checks_ledger.check_axis_arrival(rows[-1],rows,tmp_path,cfg)
    assert valid and len(records)==2
    assert all(abs(r['errors']['lateral_m'])<.002 and r['original_mask_center_updates']==1 for r in records)


@pytest.mark.parametrize('corruption',['missing_async_mask','wrong_source_camera','future_source',
    'clipped_claimed_full','forged_centroid','moving_at_arrival','missing_source_frame'])
def test_missing_or_corrupted_source_evidence_never_substitutes_reported_center(tmp_path,corruption):
    cfg,rows=replay(tmp_path)
    path=tmp_path/'frame_000007.npz'
    with np.load(path) as data:arrays={k:data[k].copy() for k in data.files}
    if corruption=='missing_async_mask':arrays['source_visual_valid']=False
    if corruption=='wrong_source_camera':arrays['source_visual_camera'][1,3]+=.05
    if corruption=='future_source':arrays['source_visual_time_s']=1.
    if corruption=='clipped_claimed_full':arrays['source_visual_mask'][:,0]=True
    if corruption=='forged_centroid':rows[2]['target_state']['segmentation_centroid_uv'][0]+=15.
    if corruption=='moving_at_arrival':rows[-1]['controller_state']['safety_previous_velocity_vw']=[.1,0.]
    if corruption=='missing_source_frame':rows=[row for row in rows if row['time_s']!=.6]
    np.savez(path,**arrays)
    assert not axis_arrival_checks_ledger.check_axis_arrival(rows[-1],rows,tmp_path,cfg)[0]


@pytest.mark.parametrize('corruption',[None,'single_view','unassociated_target'])
def test_semantic_support_requires_original_multiview_and_instance_association(tmp_path,corruption):
    cfg,rows=replay(tmp_path)
    for row in rows:
        row['target_state']['center_xyz']=[1.,0.,.8]
        state=row['controller_state']
        state['arrival_geometry_source']='verified_semantic_axis_observed_C1_support_and_fresh_SAM'
        state['support_boundary_front']=dict(row['target_state']['verified_front_anchor'],
            source='observed_C1_support_edge_axis_intersection',view_baseline_m=.1,object_center_xy=[1.,0.])
    if corruption=='single_view':rows[-1]['controller_state']['support_boundary_front']['view_baseline_m']=.01
    if corruption=='unassociated_target':rows[-1]['target_state']['center_xyz']=[4.,0.,.8]
    assert axis_arrival_checks_ledger.check_axis_arrival(rows[-1],rows,tmp_path,cfg)[0]==(corruption is None)
