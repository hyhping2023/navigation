from pathlib import Path
from types import SimpleNamespace
import numpy as np
from rgbnav.contracts import load_config
from rgbnav.lidar_map import LidarMap
from rgbnav.curvature_map import ArcChecker
from rgbnav.ray_refinement import RayRefinement


def refined_checker(grid,refinement):
    grid.ray_refinement=refinement
    return ArcChecker(grid)


def fixture():
    cfg=load_config(Path(__file__).resolve().parents[1]/'config/method_r16_final.json')
    grid=LidarMap(cfg);grid.seen.fill(1.);grid.log_odds.fill(-2.)
    return cfg,grid


def scan(cfg,time,y=0.,hole=False,pole=False):
    theta=np.arange(500)*2*np.pi/500;direction=np.column_stack((np.cos(theta),np.sin(theta)))
    origin=np.array([.2,y]);distance=np.full(500,np.inf)
    for axis in (0,1):
        for wall in (-2.,2.):
            with np.errstate(divide='ignore',invalid='ignore'):t=(wall-origin[axis])/direction[:,axis]
            distance=np.minimum(distance,np.where(t>0.,t,np.inf))
    cloud=np.column_stack((direction*distance[:,None],np.zeros(500))).astype(np.float32)
    if hole:cloud[0]=np.nan
    if pole:cloud[0]=[1.5,0.,0.]
    base=np.eye(4);base[1,3]=y
    return SimpleNamespace(tracked=True,map_from_base=base,lidar_points=cloud,lidar_time_s=time,
        lidar_diagnostics={'accepted':True,'inliers':300,'rmse_m':.006,'condition':2.})


def setup_refinement(cfg,hole=False,pole=False):
    refine=RayRefinement(cfg);refine.update(scan(cfg,0.),0.)
    refine.update(scan(cfg,.1,y=.05,hole=hole,pole=pole),.1)
    return refine


def test_body_intersection_can_be_free_while_cell_far_corner_is_not():
    cfg,grid=fixture();cell=tuple(grid.cells([1.975,0.]));grid.log_odds[cell]=3.
    # Padded body ends at1.965m; the occupied cell extends past the beam's
    # conservative free limit1.97m. Only the intersecting polygon is queried.
    pose=np.array([1.965-.2775-grid.motion_margin,0.,0.]);before=grid.log_odds.copy()
    assert not ArcChecker(grid).pose(pose[:2],pose[2])[0]
    checker=refined_checker(grid,setup_refinement(cfg))
    assert checker.batch_poses([pose],require_known=True)[0]
    assert np.array_equal(grid.log_odds,before)
    assert checker.margin==grid.motion_margin


def test_raw_obstacle_blocks_even_without_any_plane_model():
    cfg,grid=fixture();grid.log_odds[tuple(grid.cells([1.75,0.]))]=3.
    checker=refined_checker(grid,setup_refinement(cfg,pole=True))
    assert not checker.pose([1.45,0.],0.)[0]


def test_missing_beam_sector_is_not_free_space():
    cfg,grid=fixture();grid.log_odds[tuple(grid.cells([1.75,0.]))]=3.
    checker=refined_checker(grid,setup_refinement(cfg,hole=True))
    assert not checker.pose([1.45,0.],0.)[0]


def test_r16_scan_map_does_not_use_the_disabled_rgb_height_layer():
    cfg,grid=fixture();cell=tuple(grid.cells([1.75,0.]));grid.rgb_height_occupied[cell]=1.
    checker=refined_checker(grid,setup_refinement(cfg))
    assert checker.pose([1.45,0.],0.)[0]  # R16 occupancy is C1-only.


def test_unknown_space_and_repeated_stationary_scans_do_not_gain_permission():
    cfg,grid=fixture();cell=tuple(grid.cells([1.75,0.]));grid.log_odds[cell]=3.
    refine=RayRefinement(cfg);refine.update(scan(cfg,0.),0.);refine.update(scan(cfg,.1),.1)
    assert not refined_checker(grid,refine).pose([1.45,0.],0.)[0]
    refine=setup_refinement(cfg);grid.seen[tuple(grid.cells([1.4,0.]))]=0.
    assert not refined_checker(grid,refine).batch_poses([[1.45,0.,0.]],require_known=True)[0]


def test_stale_or_degenerate_current_scan_disables_refinement():
    cfg,grid=fixture();grid.log_odds[tuple(grid.cells([1.75,0.]))]=3.
    refine=setup_refinement(cfg);refine.update(scan(cfg,.1,y=.05),.4)
    assert not refined_checker(grid,refine).pose([1.45,0.],0.)[0]
