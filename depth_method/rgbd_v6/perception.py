"""Fuse RGB-D observations in the base frame using each exposure's lift pose."""
from dataclasses import replace
import math

import cv2
import numpy as np

from femto_dev.three_stage import fit_depth_se2_clouds
from rgbd_v2.depth_samples import sparse_surface_samples
from rgbd_v2.ray_cuboid import clip_segments, raster_segments
from rgbd_v5.memory import ObjectMemory, Sighting
from rgbdnav.contracts import pose_matrix, transform
from rgbdnav.odometry import RGBDOdometry, Tracking
from .lift import base_motion


def measured_depth(frame, exposure, config):
    """Discard invalid rays and returns inside the current collision proxies."""
    exposure.require_frame(frame)
    camera = config['camera']
    depth = frame.depth_m.copy()
    rows, cols = np.indices(depth.shape)
    radius = depth.shape[1] / 2
    circle = (cols + .5 - radius)**2 + (rows + .5 - depth.shape[0] / 2)**2 <= radius**2
    valid = circle & np.isfinite(depth) & (depth >= camera['depth_min_m']) & (depth <= camera['depth_max_m'])
    y, x = np.nonzero(valid)
    z = depth[y, x]
    k = np.asarray(camera['K'])
    offset = camera['pixel_center_offset']
    xyz = np.column_stack(((x + offset - k[0, 2]) * z / k[0, 0],
                           (y + offset - k[1, 2]) * z / k[1, 1], z))
    base = transform(xyz, exposure.depth_to_base(camera))
    for index, box in enumerate(config['robot']['collision_boxes_base']):
        center = np.asarray(box['center'], dtype=float)
        if index == 1:
            center[2] += exposure.depth_height_m - camera['mount_position_base_m'][2]
        own = (np.abs(base - center) <= np.asarray(box['size']) / 2).all(axis=1)
        valid[y[own], x[own]] = False
    depth[~valid] = np.nan
    return depth


class HeightAwareOdometry(RGBDOdometry):
    """RGB-D and depth registration retain geometry from both exposure times."""
    def __init__(self, config):
        super().__init__(config)
        rgb = config['development']['rgb']
        self.rgb_config = rgb
        self.fx = rgb['width'] / (2 * math.tan(math.radians(rgb['hfov_deg'] / 2)))
        self.fy = rgb['height'] / (2 * math.tan(math.radians(rgb['vfov_deg'] / 2)))

    def _rgbd_features(self, frame, exposure, extrinsic):
        depth = frame.depth_m
        yy, xx = np.indices(depth.shape, dtype=np.float32)
        z = np.nan_to_num(depth, nan=0.)
        optical = np.stack(((xx - self.k[0, 2]) * z / self.k[0, 0],
                            (yy - self.k[1, 2]) * z / self.k[1, 1], z), axis=-1)
        rgb_xyz = transform(optical, np.linalg.inv(exposure.rgb_to_base(self.config)) @ extrinsic)
        divisor = np.maximum(rgb_xyz[..., 2], 1e-9)
        u = (self.fx * rgb_xyz[..., 0] / divisor + self.rgb_config['width'] / 2 - .5).astype(np.float32)
        v = (self.fy * rgb_xyz[..., 1] / divisor + self.rgb_config['height'] / 2 - .5).astype(np.float32)
        aligned = cv2.remap(frame.rgb, u, v, cv2.INTER_LINEAR)
        valid = (rgb_xyz[..., 2] > 0) & (u >= 1) & (u < frame.rgb.shape[1] - 2)
        valid &= (v >= 1) & (v < frame.rgb.shape[0] - 2)
        feature_frame = replace(frame, rgb=aligned, depth_m=np.where(valid, depth, np.nan))
        keypoints, descriptor = self._features(feature_frame)
        pixels = np.asarray([key.pt for key in keypoints], dtype=float).reshape(-1, 2)
        indices = np.rint(pixels).astype(int)
        return pixels, descriptor, depth[indices[:, 1], indices[:, 0]]

    def _visual_fit(self, old_features, features, old_extrinsic, extrinsic):
        old_pixels, old_desc, old_depth = old_features
        pixels, desc, measured_depth = features
        if old_desc is None or desc is None:
            return None
        matches = [pair[0] for pair in self.matcher.knnMatch(old_desc, desc, k=2)
                   if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
        unique = {m.trainIdx: m for m in sorted(matches, key=lambda m: m.distance, reverse=True)}
        previous_ids = [m.queryIdx for m in unique.values()]
        current_ids = list(unique)
        if len(unique) < self.p['min_inliers']:
            return None
        z = old_depth[previous_ids]
        xy = (old_pixels[previous_ids] - self.k[:2, 2]) / np.diag(self.k)[:2]
        xyz = np.column_stack((xy * z[:, None], z))
        uv = pixels[current_ids]
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz, uv, self.k, None, iterationsCount=150,
            reprojectionError=self.p['max_reprojection_px'], confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None:
            return None
        ids = inliers.ravel()
        if len(ids) < self.p['min_inliers'] or len(ids) / len(unique) < self.p['min_inlier_ratio']:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(xyz[ids], uv[ids], self.k, None, rvec, tvec)
        current_from_previous = np.eye(4)
        current_from_previous[:3, :3] = cv2.Rodrigues(rvec)[0]
        current_from_previous[:3, 3] = tvec.ravel()
        predicted_z = transform(xyz[ids], current_from_previous)[:, 2]
        residual = float(np.median(np.abs(predicted_z - measured_depth[current_ids][ids])))
        if not math.isfinite(residual) or residual > self.p['max_depth_residual_m']:
            return None
        motion = base_motion(current_from_previous, old_extrinsic, extrinsic)
        tilt = math.acos(float(np.clip(motion[2, 2], -1., 1.)))
        if abs(motion[2, 3]) > self.p['max_nonplanar_m'] or tilt > self.p['max_roll_pitch_rad']:
            return None
        return motion, len(ids), residual

    def step(self, frame, exposure):
        exposure.require_frame(frame)
        if frame.sequence <= self.last_sequence or frame.time_s <= self.last_time:
            raise ValueError('Odometry frames must strictly increase')
        self.last_sequence, self.last_time = frame.sequence, frame.time_s
        extrinsic = exposure.depth_to_base(self.camera)
        features = self._rgbd_features(frame, exposure, extrinsic)
        cloud, normals = sparse_surface_samples(frame.depth_m, self.camera, extrinsic, stride=4)
        reference = (cloud, normals, frame.time_s, extrinsic, features)
        if len(cloud) < 80:
            return Tracking(self.pose.copy(), False, len(cloud), 'insufficient_depth_samples')
        if self.reference is None:
            # Verify the first view has enough directions to constrain SE(2).
            if fit_depth_se2_clouds(cloud, cloud, normals) is None:
                return Tracking(self.pose.copy(), False, len(cloud), 'initial_depth_geometry_degenerate')
            self.reference = reference
            return Tracking(self.pose.copy(), True, len(cloud), 'height_aware_depth_origin')
        previous, previous_normals, stamp, previous_extrinsic, old_features = self.reference
        dt = frame.time_s - stamp
        if not 0 < dt <= self.p['max_reference_age_s'] + 1e-9:
            return Tracking(self.pose.copy(), False, 0, 'depth_reference_age')
        visual = self._visual_fit(old_features, features, previous_extrinsic, extrinsic)
        initial = reverse_initial = None
        if visual is not None:
            forward = np.linalg.inv(visual[0])
            initial = [*forward[:2, 3], math.atan2(forward[1, 0], forward[0, 0])]
            reverse_initial = [*visual[0][:2, 3], math.atan2(visual[0][1, 0], visual[0][0, 0])]
        fit = fit_depth_se2_clouds(previous, cloud, normals, initial)
        reverse = fit_depth_se2_clouds(cloud, previous, previous_normals, reverse_initial) if fit is not None else None
        estimate = None
        if reverse is not None:
            rotation, translation, inliers, residual = fit
            cycle = reverse[0] @ rotation
            cycle_yaw = abs(math.atan2(cycle[1, 0], cycle[0, 0]))
            cycle_displacement = np.linalg.norm(reverse[0] @ translation + reverse[1])
            if cycle_displacement <= .006 and cycle_yaw <= .008:
                yaw = math.atan2(rotation[1, 0], rotation[0, 0])
                estimate = (np.linalg.inv(pose_matrix([*translation, yaw])), inliers, residual)
        reason = 'height_aware_bidirectional_depth' if estimate is not None else 'height_aware_rgbd_pnp'
        estimate = estimate or visual
        if estimate is None:
            return Tracking(self.pose.copy(), False, 0, 'height_aware_registration_rejected')
        motion, inliers, residual = estimate
        yaw = math.atan2(motion[1, 0], motion[0, 0])
        if (np.linalg.norm(motion[:2, 3]) > self.p['max_speed_m_s'] * dt + self.p['translation_slack_m']
                or abs(yaw) > self.p['max_yaw_rate_rad_s'] * dt + self.p['rotation_slack_rad']):
            return Tracking(self.pose.copy(), False, inliers, 'height_aware_depth_motion_jump', residual)
        proposal = pose_matrix(self.pose) @ pose_matrix([*motion[:2, 3], yaw])
        self.pose = np.array([*proposal[:2, 3], math.atan2(proposal[1, 0], proposal[0, 0])])
        self.reference = reference
        return Tracking(self.pose.copy(), True, inliers, reason, residual)


class LocalRayEvidence:
    """Keep conservative hit and ray evidence for the lift probe's map window."""
    def __init__(self, origin, resolution, size, height_band):
        self.origin = np.asarray(origin, dtype=float)
        self.resolution = resolution
        self.size = size
        self.height_band = height_band
        self.hit = np.zeros((size, size), dtype=bool)
        self.crossed = np.zeros_like(self.hit)

    def integrate(self, origin, points):
        low, high = self.height_band
        start, end = clip_segments(origin, points, [-np.inf, -np.inf, low], [np.inf, np.inf, high])
        cells = raster_segments(start[:, :2], end[:, :2], self.origin, self.resolution, self.size)
        self.crossed.ravel()[cells] = True
        hit = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
        cells = np.floor((hit[:, :2] - self.origin) / self.resolution).astype(int)
        inside = cells[((cells >= 0) & (cells < self.size)).all(axis=1)]
        self.hit[tuple(inside.T)] = True

    def free_evidence(self):
        return self.crossed & ~self.hit


class HeightAwareSemanticMemory(ObjectMemory):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        rgb = config['development']['rgb']
        self.fx = rgb['width'] / (2 * math.tan(math.radians(rgb['hfov_deg'] / 2)))
        self.fy = rgb['height'] / (2 * math.tan(math.radians(rgb['vfov_deg'] / 2)))
        self.cx = rgb['width'] / 2 - .5
        self.cy = rgb['height'] / 2 - .5

    def _project_capture(self, frame, exposure, depth_pose, rgb_pose):
        exposure.require_frame(frame)
        _, base = exposure.rays(frame, self.config['camera'], np.zeros(3))
        world_from_depth_base = pose_matrix(depth_pose)
        world_from_rgb_optical = pose_matrix(rgb_pose) @ exposure.rgb_to_base(self.config)
        optical = transform(base, np.linalg.inv(world_from_rgb_optical) @ world_from_depth_base)
        visible = optical[:, 2] > 0
        candidates = np.flatnonzero(visible)
        xyz = optical[visible]
        x = np.rint(self.fx * xyz[:, 0] / xyz[:, 2] + self.cx).astype(int)
        y = np.rint(self.fy * xyz[:, 1] / xyz[:, 2] + self.cy).astype(int)
        height, width = frame.rgb.shape[:2]
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        y, x, candidates = y[inside], x[inside], candidates[inside]
        # Keep the visible surface when several depth pixels project to one RGB pixel.
        pixels = y * width + x
        nearest_first = np.argsort(optical[candidates, 2], kind='stable')
        _, selected = np.unique(pixels[nearest_first], return_index=True)
        unique = nearest_first[selected]
        return x[unique], y[unique], base[candidates[unique]]

    def _valid_mask(self, frame, mask, score):
        return (mask.shape == frame.rgb.shape[:2] and math.isfinite(score)
                and score >= self.perception['threshold']
                and mask.sum() >= self.perception['min_mask_pixels'])

    def merge_capture(self, frame, exposure, mask, label, score, *, depth_pose, rgb_pose, anchor, slam):
        """Associate the active target with measured depth from its own capture."""
        exposure.require_frame(frame)
        if not self._valid_mask(frame, mask, score):
            return None, np.empty((0, 3))
        x, y, points = self._project_capture(frame, exposure, depth_pose, rgb_pose)
        base_points = points[mask[y, x]]
        if len(base_points) < self.minimum_points:
            return None, base_points
        point = np.median(base_points, axis=0)
        sight = Sighting(label, anchor, np.array(depth_pose, copy=True), frame.sequence, frame.depth_time_s,
                         math.atan2(point[1], point[0]), point, score)
        return self.merge(sight, slam, set()), base_points

    def observe_survey(self, frame, exposure, items, *, depth_pose, rgb_pose, anchor, slam):
        """Integrate each mask at its capture pose, including bearings outside depth range."""
        exposure.require_frame(frame)
        if frame.sequence <= self.last_survey:
            return []
        accepted = []
        if items:
            x, y, points = self._project_capture(frame, exposure, depth_pose, rgb_pose)
            rotation = exposure.rgb_to_base(self.config)[:3, :3]
            used = set()
            for item in sorted(items, key=lambda item: -item['score']):
                mask = np.asarray(item['mask'], dtype=bool)
                score = float(item['score'])
                if not self._valid_mask(frame, mask, score):
                    continue
                matched = points[mask[y, x]]
                if len(matched) >= self.minimum_points:
                    point = np.median(matched, axis=0)
                    bearing = math.atan2(point[1], point[0])
                    pose, stamp = depth_pose, frame.depth_time_s
                else:
                    point = None
                    rows, cols = np.nonzero(mask)
                    ray = rotation @ [(np.median(cols) - self.cx) / self.fx,
                                      (np.median(rows) - self.cy) / self.fy, 1.]
                    bearing = math.atan2(ray[1], ray[0])
                    pose, stamp = rgb_pose, frame.rgb_time_s
                sight = Sighting(item['label'], anchor, np.array(pose, copy=True),
                                 frame.sequence, stamp, bearing, point, score)
                index = self.merge(sight, slam, used)
                accepted.append(dict(id=index, label=sight.label, score=score,
                                     depth_points=len(matched), metric=point is not None))
        self.last_survey = frame.sequence
        self.surveys += 1
        return accepted
