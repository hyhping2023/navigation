from pathlib import Path
import numpy as np
import pytest
from rgbnav.contracts import load_config
from scripts.replay_ray_refinement import RayReplay


def fixture(tmp_path,stationary=False):
    config=load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    angles=np.arange(500)*2*np.pi/500
    cloud=np.column_stack((2*np.cos(angles),2*np.sin(angles),np.zeros(500))).astype(np.float32)
    rows=[]
    for frame,stamp in ((0,0.),(1,.1)):
        transform=np.eye(4);transform[1,3]=0. if stationary else frame*.05
        np.savez(tmp_path/f'frame_{frame:06d}.npz',map_from_base=transform,lidar_points=cloud,lidar_time_s=stamp)
        rows.append(dict(frame=frame,time_s=stamp,tracked=True,mapping_state={},
            lidar_pose=dict(accepted=True,inliers=300,rmse_m=.006,condition=2.)))
    return config,rows


def test_replay_rebuilds_views_from_actual_saved_scans(tmp_path):
    config,rows=fixture(tmp_path)
    context=RayReplay(tmp_path,rows,config).context(rows[-1],
        dict(ray_refinement_current_valid=True,ray_refinement_history_times_s=[0.,.1]))
    assert context.current.time==.1 and context.prior().time==0.


@pytest.mark.parametrize('times,valid', [([0.,.2],True),([0.,0.],True),([.1,0.],True),([0.,.1],False)])
def test_forged_future_duplicate_or_invalid_view_metadata_is_rejected(tmp_path,times,valid):
    config,rows=fixture(tmp_path)
    with pytest.raises(ValueError):
        RayReplay(tmp_path,rows,config).context(rows[-1],
            dict(ray_refinement_current_valid=valid,ray_refinement_history_times_s=times))


def test_stationary_duplicates_cannot_claim_independent_observations(tmp_path):
    config,rows=fixture(tmp_path,stationary=True)
    with pytest.raises(ValueError):
        RayReplay(tmp_path,rows,config).context(rows[-1],
            dict(ray_refinement_current_valid=True,ray_refinement_history_times_s=[0.,.1]))
