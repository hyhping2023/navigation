"""Bounded, source-attached nominal depth volume proofs in a fixed local frame.

No return means unknown. A positive query covers the complete convex volume,
including every intersecting nominal pixel cell, rather than a few ray centres.
Budgets are experimental; this module alone never authorizes a motor command.
"""
from dataclasses import dataclass
import math
import numpy as np

from .v17_pixel_volume import convex_volume_pixel_proof, transform


def box_vertices(low, high):
    low, high = np.asarray(low, float), np.asarray(high, float)
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all() or not (high > low).all():
        raise ValueError("invalid_box")
    # The exact v17 predicate expects a cyclic XY polygon with interleaved z.
    return np.array([[x, y, z] for x, y in [(low[0], low[1]), (high[0], low[1]),
                    (high[0], high[1]), (low[0], high[1])] for z in [low[2], high[2]]])


def local_from_base(pose):
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0., x], [s, c, 0., y], [0., 0., 1., 0.], [0., 0., 0., 1.]])


@dataclass(frozen=True)
class DepthWitness:
    frame_id: int
    observed_s: float
    camera_from_local: np.ndarray
    depth: np.ndarray
    position_budget_m: float
    yaw_budget_rad: float
    base_origin_xy: tuple


class FreeVolumeMemory:
    def __init__(self, anchor_id, k, optical_to_base, *, maximum_frames=32,
                 depth_range=(.25, 2.88), current_age_s=.25, static_age_s=3.):
        self.anchor_id = anchor_id
        self.k = np.array(k, float, copy=True)
        self.extrinsic = np.array(optical_to_base, float, copy=True)
        if (self.k.shape != (3, 3) or self.extrinsic.shape != (4, 4) or
            not np.isfinite(self.k).all() or not np.isfinite(self.extrinsic).all() or
            min(self.k[0, 0], self.k[1, 1]) <= 0 or
            not 1 <= maximum_frames <= 64 or not 0 < current_age_s <= static_age_s or
            not 0 < depth_range[0] < depth_range[1] or
            not np.allclose(self.extrinsic[3], [0, 0, 0, 1]) or
            not np.allclose(self.extrinsic[:3, :3].T @ self.extrinsic[:3, :3], np.eye(3), atol=1e-8)):
            raise ValueError("invalid_camera_or_archive_configuration")
        self.k.setflags(write=False); self.extrinsic.setflags(write=False)
        self.maximum_frames = maximum_frames
        self.depth_range = tuple(depth_range)
        self.current_age_s, self.static_age_s = current_age_s, static_age_s
        self.frames = []
        self.last_frame_id, self.last_time_s = -1, -math.inf
        self.tracking_valid = True

    def invalidate(self):
        # Recovery requires an explicitly new anchor/archive; insertion cannot thaw it.
        self.tracking_valid = False

    def _filter_candidates(self,candidates,vertices,now_s,horizon_s,origin,query_position_budget_m,query_yaw_budget_rad):
        return candidates

    def _pixel_volume_proof(self,*args):
        return convex_volume_pixel_proof(*args)

    def add(self, depth, pose, observed_s, frame_id, *, anchor_id, tracking_valid,
            position_budget_m=.01, yaw_budget_rad=.01):
        if anchor_id != self.anchor_id or not tracking_valid:
            self.invalidate()
            raise ValueError("untrusted_local_frame")
        if not self.tracking_valid:
            raise ValueError("archive_requires_new_localization_epoch")
        if (not isinstance(frame_id, (int, np.integer)) or frame_id <= self.last_frame_id or
            not math.isfinite(observed_s) or observed_s <= self.last_time_s):
            raise ValueError("duplicate_or_noncausal_depth")
        pose, depth = np.asarray(pose, float), np.asarray(depth)
        if (pose.shape != (3,) or not np.isfinite(pose).all() or depth.ndim != 2 or
            min(depth.shape) < 2 or depth.size > 1024*1024 or observed_s < 0 or
            not all(math.isfinite(b) and b >= 0 for b in [position_budget_m, yaw_budget_rad])):
            raise ValueError("invalid_depth_evidence")
        z = np.array(depth, dtype=np.float32, copy=True)
        z[~np.isfinite(z) | (z < self.depth_range[0]) | (z > self.depth_range[1])] = np.nan
        z.setflags(write=False)
        matrix = np.linalg.inv(local_from_base(pose) @ self.extrinsic)
        matrix.setflags(write=False)
        self.frames.append(DepthWitness(int(frame_id), observed_s, matrix, z, position_budget_m, yaw_budget_rad,tuple(pose[:2])))
        self.frames = self.frames[-self.maximum_frames:]
        self.last_frame_id, self.last_time_s = int(frame_id), observed_s

    def prove(self, vertices, now_s, *, horizon_s=0., anchor_id=None, static_scene=False,
              query_position_budget_m=.01, query_yaw_budget_rad=.01, query_origin_xy=None):
        vertices = np.asarray(vertices, float)
        if (vertices.shape != (8, 3) or not np.isfinite(vertices).all() or
            not all(math.isfinite(x) and x >= 0 for x in
                    [now_s, horizon_s, query_position_budget_m, query_yaw_budget_rad])):
            raise ValueError("invalid_volume_query")
        if anchor_id != self.anchor_id or not self.tracking_valid:
            return dict(geometry_supported=False, reason="untrusted_local_frame", motion_authorized=False)
        if now_s < self.last_time_s-1e-8:
            return dict(geometry_supported=False, reason="query_precedes_latest_observation", motion_authorized=False)
        limit = self.static_age_s if static_scene else self.current_age_s
        candidates = [f for f in reversed(self.frames) if 0 <= now_s-f.observed_s and now_s+horizon_s-f.observed_s <= limit]
        if not candidates:
            return dict(geometry_supported=False, reason="no_evidence_covering_braking_horizon", motion_authorized=False)
        # Without an explicit newer pose, the uncertainty origin is the latest
        # measured base. Callers evaluating subsequent motion pass its origin.
        origin = np.asarray(self.frames[-1].base_origin_xy if query_origin_xy is None else query_origin_xy,float)
        if origin.shape!=(2,) or not np.isfinite(origin).all():raise ValueError("invalid_query_pose_origin")
        candidates=self._filter_candidates(candidates,vertices,now_s,horizon_s,origin,query_position_budget_m,query_yaw_budget_rad)
        camera = {"K":self.k, "pixel_center_offset":.5,
                  "depth_min_m":self.depth_range[0], "depth_max_m":self.depth_range[1]}
        settings = {"integration_max_depth_m":self.depth_range[1],
                    "depth_error_constant_m":.005, "depth_error_quadratic_m":.001}
        for f in candidates:
            # Relative source/query uncertainty is added once. The AABB also
            # conservatively contains the original rotated body prism.
            source_radius=np.max(np.linalg.norm(vertices[:,:2]-f.base_origin_xy,axis=1))
            query_radius=np.max(np.linalg.norm(vertices[:,:2]-origin,axis=1))
            padding = f.position_budget_m + query_position_budget_m + source_radius*f.yaw_budget_rad+query_radius*query_yaw_budget_rad
            padding += (now_s+horizon_s-f.observed_s)*.002
            expanded = box_vertices(vertices.min(0)-[padding, padding, 0.], vertices.max(0)+[padding, padding, 0.])
            optical = transform(expanded, f.camera_from_local)
            rectangle_proven = False
            if optical[:, 2].min() >= self.depth_range[0] and optical[:, 2].max() <= self.depth_range[1]:
                uv = optical[:, :2]/optical[:, 2, None]*np.diag(self.k)[:2]+self.k[:2, 2]-.5
                low, high = np.floor(np.nextafter(uv.min(0),-np.inf)).astype(int), np.ceil(np.nextafter(uv.max(0),np.inf)).astype(int)
                if (low>=0).all() and (high<[f.depth.shape[1],f.depth.shape[0]]).all():
                    patch=f.depth[low[1]:high[1]+1,low[0]:high[0]+1]
                    # Stronger than necessary: every pixel in the projected
                    # rectangle proves the largest optical depth of the box.
                    rectangle_proven=bool(np.isfinite(patch).all() and
                        (patch-settings["depth_error_constant_m"]-settings["depth_error_quadratic_m"]*patch**2 > optical[:,2].max()).all())
            if rectangle_proven or self._pixel_volume_proof(expanded, f.camera_from_local, f.depth, camera, settings, True):
                return dict(geometry_supported=True, reason="nominal_complete_pixel_volume",
                    source_frame_id=f.frame_id, observed_s=f.observed_s, evidence_age_s=now_s-f.observed_s,
                    valid_until_s=f.observed_s+limit, uncertainty_padding_xy_m=float(padding),
                    static_scene_assumed=static_scene, budget_calibrated=False, motion_authorized=False)
        return dict(geometry_supported=False, reason="volume_not_proven_by_valid_depth", motion_authorized=False)
