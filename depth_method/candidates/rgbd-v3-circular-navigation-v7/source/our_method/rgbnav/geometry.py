"""RGB-predicted metric depth and causal visual odometry; no simulator pose input."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
from .contracts import Geometry, Observation
from .assets import model_directory


def camera_intrinsics(camera: dict) -> np.ndarray:
    if "K" in camera:
        return np.asarray(camera["K"], dtype=np.float64)
    focal = camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2))
    # Square pixels: fy equals fx, rather than applying an approximate vertical FoV.
    return np.array([[focal, 0, camera["width"] / 2], [0, focal, camera["height"] / 2], [0, 0, 1]], dtype=np.float64)


def base_from_camera(camera: dict) -> np.ndarray:
    """Optical x right/y down/z forward -> base x forward/y left/z up."""
    if "base_from_camera_usd_row_vector" in camera:
        return np.asarray(camera["base_from_camera_usd_row_vector"]).T @ np.diag([1., -1., -1., 1.])
    pitch = math.radians(camera["pitch_down_deg"])
    c, s = math.cos(pitch), math.sin(pitch)
    pitch_rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    optical_to_base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    transform = np.eye(4)
    transform[:3, :3] = pitch_rotation @ optical_to_base
    transform[2, 3] = camera["height_m"]
    return transform


def masked_points(depth: np.ndarray, mask: np.ndarray, intrinsics: np.ndarray, pose: np.ndarray,
                  minimum: float, maximum: float, stride: int = 3) -> np.ndarray:
    """Project optical-axis metric depth without Habitat's [0,1] normalization."""
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth >= minimum) & (depth <= maximum))
    u, v = u[::stride], v[::stride]
    z = depth[v, u]
    xyz = np.column_stack(((u - intrinsics[0, 2]) * z / intrinsics[0, 0],
                           (v - intrinsics[1, 2]) * z / intrinsics[1, 1], z))
    return (xyz @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


class MetricDepth:
    def __init__(self, config: dict, device: str):
        import torch
        self.torch, self.device = torch, device
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"third_party/Depth-Anything-V2/metric_depth"))
        from depth_anything_v2.dpt import DepthAnythingV2
        self.model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20)
        weights = model_directory(config["depth_model"], config["depth_revision"])/"depth_anything_v2_metric_hypersim_vits.pth"
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.input_size = config["depth_input_size"]

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        import cv2
        with self.torch.inference_mode():
            return self.model.infer_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.input_size)


class DepthPro:
    def __init__(self,config: dict,device: str):
        import torch
        import dataclasses
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"third_party/ml-depth-pro/src"))
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
        params=dataclasses.replace(DEFAULT_MONODEPTH_CONFIG_DICT,
            checkpoint_uri=str(Path(__file__).parent/"weights/depth_pro.pt"))
        self.model,self.transform=depth_pro.create_model_and_transforms(params,device=torch.device(device),precision=torch.half)
        self.model.eval();self.torch=torch
        self.focal_length=torch.tensor(float(camera_intrinsics(config["camera"])[0,0]),device=device)

    def predict(self,rgb):
        with self.torch.inference_mode():
            return self.model.infer(self.transform(np.array(rgb,copy=True)),f_px=self.focal_length)["depth"].float().cpu().numpy()


def create_depth(config,device):
    provider=config["geometry"].get("depth_provider","depth_anything_v2")
    if provider=="depth_anything_v2": return MetricDepth(config["geometry"],device)
    if provider=="depth_pro": return DepthPro(config,device)
    if provider=="moge2":
        from .moge_depth import MoGe2Depth
        return MoGe2Depth(config,device)
    raise ValueError("Unknown RGB depth provider")


def create_geometry(config,device):
    if config['geometry']['backend']=='laser_icp':
        from .laser_only_geometry import LaserOnlyGeometry
        return LaserOnlyGeometry(config)
    depth=create_depth(config,device)
    if config["geometry"]["backend"]=="rgb_lidar_icp":
        from .lidar_geometry import RGBLaserGeometry
        return RGBLaserGeometry(config,depth)
    if config["geometry"]["backend"]=="rgb_metric_pnp": return RGBMetricPnP(config,depth)
    if config["geometry"]["backend"]=="rgb_droid":
        from .droid_geometry import DroidGeometry
        return DroidGeometry(config,depth)
    raise ValueError("Unknown RGB geometry backend")


class RGBMetricPnP:
    """Initial geometry backend: metric RGB depth + ORB/PnP, without loop closure.

    A rejected estimate never advances the pose, map, or tracking reference.
    This backend must be measured against held-out validation trajectories;
    it is not a claim of DROID-SLAM accuracy or centimeter localization.
    """
    def __init__(self, config: dict, depth_model):
        import cv2
        self.cv2, self.config, self.depth_model = cv2, config, depth_model
        self.intrinsics = camera_intrinsics(config["camera"])
        self.extrinsic = base_from_camera(config["camera"])
        self.orb = cv2.ORB_create(nfeatures=3000, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    def reset(self):
        self.pose = self.extrinsic.copy()
        self.reference = None
        self.last_time = None

    def step(self, observation: Observation) -> Geometry:
        cv2, params = self.cv2, self.config["geometry"]
        if self.last_time is not None and observation.time_s <= self.last_time:
            raise ValueError("Geometry requires strictly increasing timestamps")
        self.last_time = observation.time_s
        depth = self.depth_model.predict(observation.rgb).astype(np.float32)
        valid_depth = np.isfinite(depth) & (depth >= params["min_depth_m"]) & (depth <= params["max_depth_m"])
        depth[~valid_depth] = np.nan
        if valid_depth.mean() < .05:
            return Geometry(depth,self.pose.copy(),self.pose @ np.linalg.inv(self.extrinsic),False,0)
        keypoints, descriptors = self.orb.detectAndCompute(cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2GRAY), None)
        tracked, inliers = False, 0
        if self.reference is None:
            tracked = descriptors is not None and len(keypoints) >= params["min_tracking_inliers"] and valid_depth.mean() > .05
        elif descriptors is not None:
            old_keypoints, old_descriptors, old_depth = self.reference
            matches = self.matcher.knnMatch(old_descriptors, descriptors, k=2)
            matches = [m[0] for m in matches if len(m) == 2 and m[0].distance < .75 * m[1].distance]
            xyz, pixels = [], []
            for match in matches:
                u, v = old_keypoints[match.queryIdx].pt
                z = old_depth[min(round(v), old_depth.shape[0]-1), min(round(u), old_depth.shape[1]-1)]
                if not np.isfinite(z) or z < params.get('min_tracking_depth_m', params['min_depth_m']):
                    continue
                xyz.append([(u-self.intrinsics[0, 2])*z/self.intrinsics[0, 0],
                            (v-self.intrinsics[1, 2])*z/self.intrinsics[1, 1], z])
                pixels.append(keypoints[match.trainIdx].pt)
            if len(xyz) >= params["min_tracking_inliers"]:
                ok, rvec, tvec, selected = cv2.solvePnPRansac(
                    np.asarray(xyz, np.float64), np.asarray(pixels, np.float64), self.intrinsics, None,
                    iterationsCount=150, reprojectionError=params["max_reprojection_error_px"], confidence=.999,
                    flags=cv2.SOLVEPNP_ITERATIVE)
                if ok and selected is not None:
                    inliers = len(selected)
                    rotation, _ = cv2.Rodrigues(rvec)
                    angle = np.linalg.norm(rvec)
                    # Reference may be older than one frame following a dropped observation.
                    delta_t = observation.time_s - self.reference_time
                    limit_scale = max(1., delta_t * self.config["execution"]["observation_hz"])
                    tracked = (inliers >= params["min_tracking_inliers"] and
                               np.linalg.norm(tvec) <= params["max_translation_per_frame_m"] * limit_scale and
                               angle <= params["max_rotation_per_frame_rad"] * limit_scale)
                    if tracked:
                        current_from_reference = np.eye(4)
                        current_from_reference[:3, :3], current_from_reference[:3, 3] = rotation, tvec[:, 0]
                        self.pose = self.pose @ np.linalg.inv(current_from_reference)
        if tracked:
            self.reference = keypoints, descriptors, depth
            self.reference_time = observation.time_s
        base_pose = self.pose @ np.linalg.inv(self.extrinsic)
        # Known planar differential-drive kinematics, with no world pose input.
        if tracked:
            yaw = math.atan2(base_pose[1, 0], base_pose[0, 0])
            c, s = math.cos(yaw), math.sin(yaw)
            base_pose[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            base_pose[2, 3] = 0.
            self.pose = base_pose @ self.extrinsic
        return Geometry(depth, self.pose.copy(), base_pose, tracked, inliers)
