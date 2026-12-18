"""Causal RGB-D ORB/PnP odometry with measured-depth and planar-motion checks.

This is local odometry, not a loop-closing SLAM backend. Rejected estimates do
not advance the reference or map. A lost reference cannot silently reinitialize.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from .contracts import base_from_optical, pose_matrix


@dataclass
class Tracking:
    pose: np.ndarray
    tracked: bool
    inliers: int
    reason: str
    depth_residual_m: float | None = None


class RGBDOdometry:
    def __init__(self, config):
        self.config = config; self.camera = config['camera']; self.p = config['geometry']
        self.k = np.asarray(self.camera['K'], float).copy()
        # OpenCV feature coordinates are centred at integer pixels; the saved K uses +.5.
        self.k[:2, 2] -= self.camera['pixel_center_offset']
        self.extrinsic = base_from_optical(self.camera)
        self.orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.pose = np.zeros(3); self.reference = None; self.last_time = -math.inf
        self.last_sequence = -1; self.initialized = False

    def _features(self, frame):
        valid = np.isfinite(frame.depth_m) & (frame.depth_m >= self.camera['depth_min_m']) & (frame.depth_m <= self.camera['depth_max_m'])
        # Avoid cross-surface depth interpolation near a discontinuity.
        depth = np.where(valid, frame.depth_m, 0).astype(np.float32)
        low = cv2.erode(depth, np.ones((3, 3), np.uint8))
        high = cv2.dilate(depth, np.ones((3, 3), np.uint8))
        mask = (valid & (low > 0) & ((high - low) < .04 + .02 * depth)).astype(np.uint8) * 255
        kp, desc = self.orb.detectAndCompute(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), mask)
        return kp, desc

    def step(self, frame):
        frame.validate(self.config)
        if frame.time_s <= self.last_time or frame.sequence <= self.last_sequence:
            raise ValueError('RGB-D time and sequence must strictly increase')
        self.last_time = frame.time_s; self.last_sequence = frame.sequence
        kp, desc = self._features(frame)
        def rejected(reason, count=0, residual=None):
            return Tracking(self.pose.copy(), False, count, reason, residual)
        if desc is None or len(kp) < self.p['min_inliers']:
            return rejected('insufficient_rgbd_features')
        pixels = np.asarray([k.pt for k in kp])
        spread = np.prod(np.ptp(pixels, axis=0)) / (self.camera['width'] * self.camera['height'])
        if spread < self.p['min_feature_spread_fraction']:
            return rejected('features_not_spatially_distributed')
        if self.reference is None:
            self.reference = (kp, desc, frame.depth_m.copy(), frame.time_s)
            self.initialized = True
            return Tracking(self.pose.copy(), True, len(kp), 'rgbd_origin_initialized')
        old_kp, old_desc, old_depth, old_time = self.reference
        dt = frame.time_s - old_time
        if dt > self.p['max_reference_age_s']:
            return rejected('rgbd_reference_lost_requires_reset')
        pairs = self.matcher.knnMatch(old_desc, desc, k=2)
        matches = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .72 * b.distance]
        # Enforce unique current features; repeated patterns must not multiply support.
        unique = {}; xyz = []; uv = []; current_depth = []
        for m in sorted(matches, key=lambda m: m.distance):
            if m.trainIdx in unique: continue
            unique[m.trainIdx] = True
            u, v = old_kp[m.queryIdx].pt; x, y = kp[m.trainIdx].pt
            z = old_depth[int(round(v)), int(round(u))]
            now = frame.depth_m[int(round(y)), int(round(x))]
            if not (np.isfinite(z) and np.isfinite(now) and self.camera['depth_min_m'] <= z <= self.camera['depth_max_m'] and self.camera['depth_min_m'] <= now <= self.camera['depth_max_m']): continue
            xyz.append([(u - self.k[0, 2]) * z / self.k[0, 0], (v - self.k[1, 2]) * z / self.k[1, 1], z])
            uv.append([x, y]); current_depth.append(now)
        if len(xyz) < self.p['min_inliers']: return rejected('insufficient_rgbd_matches')
        xyz, uv = np.asarray(xyz, float), np.asarray(uv, float)
        ok, rvec, tvec, selected = cv2.solvePnPRansac(xyz, uv, self.k, None,
            iterationsCount=150, reprojectionError=self.p['max_reprojection_px'], confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or selected is None: return rejected('rgbd_pnp_rejected')
        ids = selected.ravel(); count = len(ids)
        if count < self.p['min_inliers'] or count / len(xyz) < self.p['min_inlier_ratio']:
            return rejected('rgbd_pnp_insufficient_inliers', count)
        rvec, tvec = cv2.solvePnPRefineLM(xyz[ids], uv[ids], self.k, None, rvec, tvec)
        rotation = cv2.Rodrigues(rvec)[0]
        predicted_z = (xyz[ids] @ rotation.T + tvec.ravel())[:, 2]
        residual = float(np.median(np.abs(predicted_z - np.asarray(current_depth)[ids])))
        if residual > self.p['max_depth_residual_m']:
            return rejected('rgbd_metric_depth_inconsistent', count, residual)
        current_from_old = np.eye(4); current_from_old[:3, :3] = rotation; current_from_old[:3, 3] = tvec.ravel()
        proposal = pose_matrix(self.pose) @ self.extrinsic @ np.linalg.inv(current_from_old) @ np.linalg.inv(self.extrinsic)
        yaw = math.atan2(proposal[1, 0], proposal[0, 0])
        dyaw = math.atan2(math.sin(yaw - self.pose[2]), math.cos(yaw - self.pose[2]))
        distance = np.linalg.norm(proposal[:2, 3] - self.pose[:2])
        tilt = math.acos(float(np.clip(proposal[2, 2], -1, 1)))
        if abs(proposal[2, 3]) > self.p['max_nonplanar_m'] or tilt > self.p['max_roll_pitch_rad']:
            return rejected('rgbd_nonplanar_estimate', count, residual)
        if distance > self.p['max_speed_m_s'] * dt + self.p['translation_slack_m'] or abs(dyaw) > self.p['max_yaw_rate_rad_s'] * dt + self.p['rotation_slack_rad']:
            return rejected('rgbd_motion_jump', count, residual)
        self.pose = np.array([proposal[0, 3], proposal[1, 3], yaw])
        self.reference = (kp, desc, frame.depth_m.copy(), frame.time_s)
        return Tracking(self.pose.copy(), True, count, 'measured_rgbd_pnp', residual)
