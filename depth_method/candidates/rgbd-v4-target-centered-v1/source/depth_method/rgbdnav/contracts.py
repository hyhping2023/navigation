"""Camera-only boundary. No pose, scan, simulator geometry, or oracle goal inputs."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    c = json.loads(Path(path or ROOT / 'config/method_v1.json').read_text())
    if c['method_revision'] != 'rgbd-v1' or c['baseline'] != 'v8final':
        raise ValueError('Expected independent rgbd-v1 based on v8final')
    if c['sensors'] != dict(rgb=True, metric_depth=True, lidar=False, imu=False,
                            wheel_odometry_for_localization=False):
        raise ValueError('V1 accepts aligned RGB-D only; no fallback sensors')
    if c['geometry']['backend'] != 'measured_rgbd_pnp' or c['geometry']['monocular_depth']:
        raise ValueError('Measured metric depth is required')
    camera = c['camera']; k = np.asarray(camera['K'], float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or camera['depth_min_m'] <= 0
            or camera['depth_max_m'] <= camera['depth_min_m']):
        raise ValueError('Invalid camera calibration')
    m = c['mapping']
    if m['unknown_is_traversable'] or not m['sticky_obstacles']:
        raise ValueError('Unknown cannot authorize motion; obstacles must persist')
    if not 0 < m['resolution_m'] <= 0.1 or not 0 < m['z_resolution_m'] <= 0.1:
        raise ValueError('Invalid voxel resolution')
    if m['z_max_m'] < c['robot']['height_m'] or m['z_min_m'] > .05:
        raise ValueError('Collision height range must cover the fixed robot')
    if c['execution']['allow_backward_stages'] != [1]:
        raise ValueError('Reverse is restricted to stage 1')
    return c


@dataclass(frozen=True)
class RGBDFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    time_s: float
    rgb_time_s: float
    depth_time_s: float
    sequence: int

    def validate(self, config):
        camera = config['camera']; h, w = camera['height'], camera['width']
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise ValueError('RGB must be aligned HxWx3 uint8')
        if self.depth_m.shape != (h, w) or self.depth_m.dtype not in (np.float32, np.float64):
            raise ValueError('Depth must be optical-axis metres on the RGB pixel grid')
        stamps = [self.time_s, self.rgb_time_s, self.depth_time_s]
        if not all(math.isfinite(x) and x >= 0 for x in stamps):
            raise ValueError('Invalid sensor timestamps')
        if max(stamps) - min(stamps) > camera['max_sync_error_s'] + 1e-9:
            raise ValueError('Unsynchronized RGB-D')
        if not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError('Invalid sensor sequence')
        # 0, NaN, infinity and out-of-range returns are unknown, never max-range free rays.
        return self

    @classmethod
    def from_arrays(cls, packet, config):
        allowed = {'rgb', 'depth_m', 'time_s', 'rgb_time_s', 'depth_time_s', 'sequence'}
        if set(packet) != allowed:
            raise ValueError('Only RGB-D sensor fields are permitted: ' + ','.join(sorted(set(packet) ^ allowed)))
        return cls(**packet).validate(config)


def depth_from_mm(image):
    if image.dtype != np.uint16 or image.ndim != 2:
        raise ValueError('Expected a uint16 millimetre depth PNG')
    depth = image.astype(np.float32) * .001
    depth[image == 0] = np.nan
    return depth


def base_from_optical(camera):
    pitch = math.radians(camera['pitch_down_deg']); c, s = math.cos(pitch), math.sin(pitch)
    t = np.eye(4)
    t[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    t[:3, 3] = camera['mount_position_base_m']
    return t


def pose_matrix(pose):
    x, y, yaw = pose; c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.]])


def project_depth(depth, camera, stride=1, mask=None):
    k = np.asarray(camera['K']); offset = camera['pixel_center_offset']
    valid = np.isfinite(depth) & (depth >= camera['depth_min_m']) & (depth <= camera['depth_max_m'])
    if mask is not None:
        valid &= np.asarray(mask, bool)
    sample = np.zeros_like(valid); sample[::stride, ::stride] = True
    v, u = np.nonzero(valid & sample); z = depth[v, u]
    return np.column_stack(((u + offset - k[0, 2]) * z / k[0, 0],
                            (v + offset - k[1, 2]) * z / k[1, 1], z))


def transform(points, matrix):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def camera_visibility(camera):
    k = np.asarray(camera['K']); width, height = camera['width'], camera['height']
    vfov = 2 * math.atan(height / (2 * k[1, 1])); hfov = 2 * math.atan(width / (2 * k[0, 0]))
    bottom = math.radians(camera['pitch_down_deg']) + vfov / 2
    ground = camera['mount_position_base_m'][2] / math.tan(bottom) if 0 < bottom < math.pi / 2 else None
    return dict(hfov_deg=math.degrees(hfov), vfov_deg=math.degrees(vfov),
                nearest_floor_from_optical_center_m=ground,
                nearest_floor_from_base_m=None if ground is None else ground + camera['mount_position_base_m'][0])
