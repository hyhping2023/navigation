"""Causal SLAM map/ray handoff in the original map frame, without raster warps.

The station-to-map transform is computed from two estimates of the same
handoff base: archived SLAM pose and live reference-scan registration. Neither
simulator pose nor numeric world goal is used. Original occupancy is retained.
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from .curvature_map import ArcChecker
from .geometry import base_from_camera
from .lidar_contracts import LidarGeometry
from .lidar_map import LidarMap
from .motion_lease import leased_motion_safe
from .relative_pose import matrix


def pose_vector(transform):
    return np.r_[transform[:2, 3], np.arctan2(transform[1, 0], transform[0, 0])]


def geometry(config, points, transform, stamp, diagnostics):
    return LidarGeometry(depth_m=np.full((480, 640), np.nan, np.float32),
        map_from_base=transform, map_from_camera=transform@base_from_camera(config['camera']),
        tracked=bool(diagnostics.get('accepted')), inliers=diagnostics.get('inliers', 0),
        source='laser_icp', lidar_points=np.asarray(points, np.float32),
        lidar_time_s=float(stamp), lidar_diagnostics=dict(diagnostics))


def pack_archive(folder):
    """Select controller-owned arrays only, and the last five seconds of rays."""
    folder = Path(folder)
    files = sorted(folder.glob('frame_*.npz'))
    if not files:
        raise ValueError('No SLAM controller snapshots')
    with np.load(files[-1]) as last:
        arrays = {'handoff_'+name: last[name].copy() for name in LidarMap.FIELDS}
        for name in ['origin', 'resolution', 'map_time_s', 'map_from_base', 'map_revision', 'pose_uncertainty_m']:
            arrays['handoff_'+name] = last[name].copy()
        stamp = float(last['map_time_s'])
    rows = {int(row['frame']): row for row in map(json.loads, (folder/'predictions.jsonl').read_text().splitlines())}
    points, transforms, times, quality = [], [], [], []
    for source in files[max(0, len(files)-52):]:
        with np.load(source) as saved:
            time = float(saved['observation_time_s'])
            if not stamp-5. <= time <= stamp:
                continue
            info = rows[int(source.stem.split('_')[1])]['lidar_pose']
            points.append(saved['lidar_points'].copy())
            transforms.append(saved['map_from_base'].copy())
            times.append(time)
            quality.append([float(info.get('accepted', False)), info.get('inliers', 0),
                            info.get('rmse_m', 1.), info.get('condition', 1e9)])
    arrays.update(handoff_history_points=np.stack(points), handoff_history_transforms=np.stack(transforms),
        handoff_history_times=np.asarray(times), handoff_history_quality=np.asarray(quality))
    return arrays


def restore_grid(config, arrays):
    expected = {'handoff_'+name for name in LidarMap.FIELDS} | {
        'handoff_origin', 'handoff_resolution', 'handoff_map_time_s', 'handoff_map_from_base',
        'handoff_map_revision', 'handoff_pose_uncertainty_m', 'handoff_history_points',
        'handoff_history_transforms', 'handoff_history_times', 'handoff_history_quality'}
    if set(arrays) != expected:
        raise ValueError('Unexpected handoff fields')
    grid = LidarMap(config)
    shape = arrays['handoff_seen'].shape
    if len(shape) != 2 or min(shape) < 10 or max(shape) > config['mapping']['max_grid_cells']:
        raise ValueError('Invalid handoff grid shape')
    for name in grid.FIELDS:
        value = np.asarray(arrays['handoff_'+name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('Invalid handoff layer '+name)
        setattr(grid, name, value.copy())
    if not np.isclose(float(arrays['handoff_resolution']), grid.resolution):
        raise ValueError('Handoff resolution differs from navigation')
    grid.origin = np.asarray(arrays['handoff_origin'], float).copy()
    grid.time = float(arrays['handoff_map_time_s'])
    grid.revision = int(arrays['handoff_map_revision'])
    grid.uncertainty_m = float(arrays['handoff_pose_uncertainty_m'])
    grid._distance = None
    grid.previous_pose = None
    times = np.asarray(arrays['handoff_history_times'])
    if not len(times) or np.any(np.diff(times) <= 0) or times[-1] > grid.time or times[0] < grid.time-5.-1e-8:
        raise ValueError('Noncausal or stale handoff history')
    for points, transform, stamp, quality in zip(arrays['handoff_history_points'],
            arrays['handoff_history_transforms'], times, arrays['handoff_history_quality'], strict=True):
        diagnostics = dict(accepted=bool(quality[0]), inliers=int(quality[1]),
                           rmse_m=float(quality[2]), condition=float(quality[3]))
        grid.ray_refinement.update(geometry(config, points, transform, stamp, diagnostics), float(stamp))
    return grid


def footprint_diagnosis(grid, pose):
    checker = ArcChecker(grid)
    body = checker.cells_under_body(pose[:2], pose[2], 0.)
    padded = checker.cells_under_body(pose[:2], pose[2], checker.margin)
    if body is None or padded is None:
        return dict(passed=False, reason='map_boundary', margin_m=checker.margin)
    raw = checker.occupied[tuple(padded.T)]
    body_unknown = float((~checker.known[tuple(body.T)]).mean())
    refined = bool(checker.batch_poses([pose])[0])
    reason = ('checked_footprint' if not raw.any() and refined else
              'current_and_independent_C1_polygon_free' if refined else
              'observed_obstacle_in_sweep' if raw.any() else 'insufficient_visibility')
    return dict(passed=refined, reason=reason, margin_m=checker.margin,
        raw_occupied_padded_cells=int(raw.sum()), body_unknown_fraction=body_unknown,
        blocking_cells=padded[raw].tolist(),
        blocking_centers=grid.xy(padded[raw]).tolist(),
        current_ray_valid=grid.ray_refinement.current is not None,
        independent_ray_valid=grid.ray_refinement.prior() is not None,
        historical_views=len(grid.ray_refinement.history))


class StationFrameChecker:
    """Keep occupancy in map coordinates; expose SE2 queries in station coordinates."""
    def __init__(self, grid, map_from_station):
        self.grid = grid
        self.transform = np.asarray(map_from_station)
        self.native = ArcChecker(grid)
        self.margin = self.native.margin
        self.last_reason = 'unchecked'
        known, occupied = grid.layers()
        self.distance = (distance_transform_edt(~occupied)-distance_transform_edt(occupied))*grid.resolution
        self.visibility = distance_transform_edt(known)*grid.resolution

    def map_poses(self, poses):
        q = np.asarray(poses, float).reshape(-1, 3)
        xy = q[:, :2]@self.transform[:2, :2].T + self.transform[:2, 3]
        yaw = q[:, 2] + np.arctan2(self.transform[1, 0], self.transform[0, 0])
        return np.column_stack((xy, np.arctan2(np.sin(yaw), np.cos(yaw))))

    def batch_poses(self, poses, **kwargs):
        return self.native.batch_poses(self.map_poses(poses), **kwargs)

    def obstacle_residual(self, poses):
        q = self.map_poses(poses)
        a, b, c, d = self.grid.config['robot']['footprint_xy_m']
        x, y = np.meshgrid(np.linspace(a, c, 7), np.linspace(b, d, 5))
        x, y = x.ravel(), y.ravel()
        cs, sn = np.cos(q[:, 2, None]), np.sin(q[:, 2, None])
        points = np.stack((q[:, 0, None]+cs*x-sn*y, q[:, 1, None]+sn*x+cs*y), axis=-1)
        indices = (points-self.grid.origin)/self.grid.resolution-.5
        distance = map_coordinates(self.distance, np.moveaxis(indices, -1, 0), order=1,
                                   mode='constant', cval=-1.)
        visible = map_coordinates(self.visibility, np.moveaxis(indices, -1, 0), order=1,
                                  mode='constant', cval=0.)
        # Soft costs guide optimization only. Final rectangle/sector and lease
        # gates still enforce their original margin and unknown-space rules.
        return np.r_[np.maximum(0., self.margin-distance.min(1))/.04,
                     np.maximum(0., .03-visible.min(1))/.03]


class HandoffSafety:
    def __init__(self, config, arrays):
        self.config = config
        self.grid = restore_grid(config, arrays)
        self.handoff_base = np.asarray(arrays['handoff_map_from_base'])
        self.map_from_station = None
        self.time_offset = self.grid.time+.1
        self.last_stamp = -1.

    def attach(self, station_pose):
        if self.map_from_station is not None:
            raise ValueError('Handoff transform is locked after attachment')
        self.map_from_station = self.handoff_base@np.linalg.inv(matrix(station_pose))

    def update(self, points, station_pose, stamp, diagnostics):
        if self.map_from_station is None:
            self.attach(station_pose)
        if stamp <= self.last_stamp:
            raise ValueError('Noncausal handoff observation')
        self.last_stamp = stamp
        time = self.time_offset+stamp
        transform = self.map_from_station@matrix(station_pose)
        current = geometry(self.config, points, transform, time, diagnostics)
        if not current.tracked:
            raise ValueError('Untracked observation cannot update handoff map')
        self.grid.update(current, time)

    def checker(self):
        return StationFrameChecker(self.grid, self.map_from_station)

    def diagnosis(self, station_pose):
        q = pose_vector(self.map_from_station@matrix(station_pose))
        return footprint_diagnosis(self.grid, q)

    def command(self, station_pose, previous, requested, checker=None):
        checker = checker or self.checker()
        safe = leased_motion_safe(checker, station_pose, previous, requested)
        return (np.asarray(requested).copy() if safe else np.zeros(2)), dict(passed=bool(safe),
            reason=checker.last_reason, margin_m=checker.margin,
            model='unchanged_R16_rectangle_and_all_early_brakes', full_slam_history=True,
            independent_raw_ray_queries=True, single_scan_plane_only=True)
