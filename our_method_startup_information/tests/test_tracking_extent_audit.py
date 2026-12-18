"""Saved mask arithmetic and causal source projection independently gate arrival."""
import copy
import sys
from pathlib import Path
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera
from rgbnav.visual_tracking import associated_visual_tracks
sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from tracking_extent_checks import check_tracking_extent


def scene(tmp_path):
    cfg=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    base=np.eye(4);camera=base_from_camera(cfg['camera'])
    seed=np.zeros((480,640),bool);seed[100:200,270:370]=True
    full=np.zeros_like(seed);full[90:220,270:370]=True
    hint=dict(support_mask=seed,confirmed_seed=True,semantic_source_time_s=0.,maximum_seed_age_s=60.)
    detection=associated_visual_tracks([dict(mask=full,score=.9)],hint,'toaster',allow_extent_growth=True)[0]
    names=('score','tracking_support_overlap','tracking_seed_coverage','tracking_support_iou','tracking_area_ratio','tracking_association_rule')
    metrics={k:detection[k] for k in names}
    history=[]
    for frame,stamp in enumerate((0.,.9,1.,1.1)):
        tracked=frame>=2
        state=dict(laser_front_confirmation=dict(center_xy=[1.,0.],normal_xy=[-1.,0.],range_sensor_time_s=stamp),
            support_boundary_front=dict(geometry_ready=True),
            station_detection_times_s=[1.,1.1] if frame==3 else [],station_detection_counts=[1,1] if frame==3 else [])
        visual=dict(confirmed=True,visual_last_seen_s=stamp if tracked else 0.,
            visual_association='causal_visual_prompt_track' if tracked else 'depth_associated_RGB',
            semantic_tracking_seed_time_s=0.,visual_tracking_metrics=copy.deepcopy(metrics) if tracked else None)
        history.append(dict(frame=frame,time_s=stamp,controller_state=state,target_state=visual))
        data=dict(map_from_base=base,lidar_time_s=np.array(stamp),source_visual_valid=np.array(True),
            source_visual_time_s=np.array(stamp if tracked else 0.),source_visual_mask=full if tracked else seed,
            source_visual_camera=camera)
        if tracked:data.update(source_tracking_support_mask=seed,source_tracking_seed_mask=seed,
            source_tracking_seed_camera=camera,source_tracking_seed_time_s=np.array(0.))
        np.savez_compressed(tmp_path/f'frame_{frame:06d}.npz',**data)
    return cfg,history


def test_full_mask_rule_replays_from_raw_arrays_and_original_classified_seed(tmp_path):
    cfg,history=scene(tmp_path)
    passed,records=check_tracking_extent(history[-1],history,tmp_path,cfg)
    assert passed and len(records)==2
    assert all(r['candidate_overlap']<.8 and r['classified_seed_coverage']==1. for r in records)


@pytest.mark.parametrize('corruption',['support','seed','seed_time','metrics','score','pose'])
def test_tracking_arrival_replay_rejects_changed_masks_timestamps_or_metrics(tmp_path,corruption):
    cfg,history=scene(tmp_path);path=tmp_path/'frame_000002.npz'
    with np.load(path) as z:data={k:z[k].copy() for k in z.files}
    if corruption=='support':data['source_tracking_support_mask'][110,300]=False
    if corruption=='seed':data['source_tracking_seed_mask'][110,300]=False
    if corruption=='seed_time':data['source_tracking_seed_time_s']=np.array(-1.)
    if corruption=='pose':data['map_from_base'][0,3]+=.1
    if corruption=='metrics':history[2]['target_state']['visual_tracking_metrics']['tracking_support_overlap']=.9
    if corruption=='score':history[2]['target_state']['visual_tracking_metrics']['score']=.6
    np.savez_compressed(path,**data)
    passed,records=check_tracking_extent(history[-1],history,tmp_path,cfg)
    assert not passed,records
