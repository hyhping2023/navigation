"""Exact padded rotation admits real C1-certified pockets without carving."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from rgbnav.active_search import ActiveSearch
from rgbnav.contracts import load_config
from rgbnav.evaluation import read_json
from rgbnav.lidar_map import LidarMap
from rgbnav.planning_clearance import PlanningChecker
from rgbnav.rotation_clearance import RotationClearance
from scripts.replay_ray_refinement import RayReplay
from test_practical_motion import free_grid


PROJECT=Path(__file__).parents[1]
def config():return load_config(PROJECT/'config/method_r16_final.json')


def test_original_safe_pocket_rejected_by_old_circle_overbound_is_admitted():
    folder=PROJECT/'tests/fixtures/recorded_maps/rotation_pocket';rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
    row=next(r for r in rows if r['frame']==99);c=config();grid=LidarMap(c)
    with np.load(folder/'frame_000099.npz') as z:
        for name in grid.FIELDS:setattr(grid,name,z[name].copy())
        grid.origin=z['origin'].copy();grid.time=row['time_s'];grid.uncertainty_m=float(z['pose_uncertainty_m'])
        grid.ray_refinement=RayReplay(folder,rows,c).context(row,z)
    xy=np.array([-.775,-.775]);checker=PlanningChecker(grid);rotation=RotationClearance(grid,checker)
    old=ndimage.distance_transform_edt(checker.known&~checker.occupied)*grid.resolution
    assert old[tuple(grid.cells(xy))]<rotation.radius+grid.resolution/np.sqrt(2)
    assert rotation.clear(xy)
    poses=np.column_stack((np.tile(xy,(211,1)),np.linspace(-np.pi,np.pi,211)))
    assert checker.batch_poses(poses,require_known=True).all()
    # A coarser historical121-angle probe missed a blocked orientation here.
    # Preserve its rejection when replaying the canonical0.03rad sweep.
    assert not rotation.clear([.075,-.775])


@pytest.mark.parametrize('kind',['obstacle','unknown'])
def test_every_admitted_rotation_keeps_the_same_padded_body_and_map(kind):
    c=config();grid=free_grid(c);indices=np.indices(grid.seen.shape).transpose(1,2,0);xy=grid.xy(indices)
    mask=xy[:,:,0]>.9
    if kind=='obstacle':grid.log_odds[mask]=4.
    else:grid.seen[mask]=0.
    before={key:getattr(grid,key).copy() for key in grid.FIELDS};checker=PlanningChecker(grid)
    rotation=RotationClearance(grid,checker)
    for x in np.arange(-.2,.71,.05):
        q=grid.xy(grid.cells([x,0.]))
        if rotation.clear(q):
            poses=np.column_stack((np.tile(q,(211,1)),np.linspace(-np.pi,np.pi,211)))
            assert checker.batch_poses(poses,require_known=True).all()
    assert not rotation.clear([.7,0.])
    assert all(np.array_equal(value,getattr(grid,key)) for key,value in before.items())


def test_visit_penalty_applies_to_actual_retracted_waypoint_not_remote_frontier():
    c=config();c['active_exploration']['waypoint_horizon_m']=.65
    grid=free_grid(c);indices=np.indices(grid.seen.shape).transpose(1,2,0);xy=grid.xy(indices)
    grid.semantic_weight.fill(1.);grid.semantic_sum.fill(.1)
    grid.semantic_sum[xy[:,:,1]>.05]=.9
    ring=(np.linalg.norm(xy,axis=2)>.4)&(np.linalg.norm(xy,axis=2)<.95)&(xy[:,:,1]>.05)
    grid.visits[ring]=20.
    search=ActiveSearch(c);goals=search.goals(grid,np.zeros(3),0.)
    assert len(goals) and search.last_info['actual_waypoint_scored']
    assert goals[0,1]<.05
