"""A known visual centroid corrects an old tangent seed; metadata alone cannot."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scripts import axis_arrival_checks_v2 as audited

spec=importlib.util.spec_from_file_location('arrival_fixture',Path(__file__).with_name('test_axis_arrival_audit.py'))
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


def full_visual_replay(tmp_path):
    config,rows=fixture.replay(tmp_path)
    mask=np.zeros((480,640),bool);mask[180:300,280:360]=True
    for row in rows[1:]:
        row['semantic_detection_count']=1;row['tracked_target_mask_count']=0
        row['target_state'].update(visual_association='depth_associated_RGB',visual_horizontal_complete=True)
        row['target_state']['verified_front_anchor']['center_xy']=[1.,.07]
        row['controller_state']['laser_front_confirmation']={'center_xy':[123.,456.]}
        path=tmp_path/f"frame_{row['frame']:06d}.npz"
        with np.load(path) as source:arrays={key:source[key].copy() for key in source.files}
        arrays['mask']=mask;np.savez(path,**arrays)
    return config,rows


def test_raw_full_mask_reconstructs_center_without_trusting_reported_center(tmp_path):
    config,rows=full_visual_replay(tmp_path)
    original,_=fixture.module.check_axis_arrival(rows[-1],rows,tmp_path,config)
    valid,records=audited.check_axis_arrival(rows[-1],rows,tmp_path,config)
    assert not original and valid and len(records)==2
    assert all(abs(r['errors']['lateral_m'])<.002 for r in records)


@pytest.mark.parametrize('corruption',['clipped_mask','stale_image','tracking_claim','moving_robot','wrong_standoff'])
def test_visual_replay_keeps_full_extent_freshness_motion_and_distance_gates(tmp_path,corruption):
    config,rows=full_visual_replay(tmp_path)
    if corruption=='clipped_mask':
        path=tmp_path/'frame_000010.npz'
        with np.load(path) as source:arrays={key:source[key].copy() for key in source.files}
        arrays['mask'][:,0]=True;np.savez(path,**arrays)
    if corruption=='stale_image':rows[1]['target_state']['visual_last_seen_s']=0.
    if corruption=='tracking_claim':rows[1]['target_state']['visual_association']='causal_visual_prompt_track'
    if corruption=='moving_robot':rows[1]['controller_state']['safety_previous_velocity_vw']=[.1,0.]
    if corruption=='wrong_standoff':rows[-1]['controller_state']['selected_standoff_m']=.8
    assert not audited.check_axis_arrival(rows[-1],rows,tmp_path,config)[0]
