"""Measured depth corroboration for local motion; prediction cannot supply rank.

The extracted v17 solver is unchanged. This adapter adds diagnostics, final-pose
rechecks, inverse consistency and two sampling densities before sensor fusion.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree

from .v17_depth_core import fit_depth_se2_clouds, sparse_surface_samples


def matrix(pose):
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


def vector(transform):
    return np.array([transform[0, 2], transform[1, 2], math.atan2(transform[1, 0], transform[0, 0])])


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def optical_to_base(gl_row):
    row = np.asarray(gl_row)
    result = np.eye(4)
    result[:3, :3] = row[:3, :3].T @ np.diag([1., -1., -1.])
    result[:3, 3] = row[3, :3]
    return result


def cloud(depth, k, extrinsic, stride):
    z = np.where(np.isfinite(depth) & (depth >= .25) & (depth <= 2.88), depth, np.nan)
    return sparse_surface_samples(z, {"K": k, "pixel_center_offset": .5}, extrinsic, stride)


def quality(source, target, normals, current_from_reference):
    if min(len(source), len(target)) < 80:
        return {"accepted": False, "reason": "insufficient_surface_points",
                "source_points": len(source), "target_points": len(target)}
    transform = matrix(current_from_reference)
    rotated = source.copy()
    rotated[:, :2] = source[:, :2] @ transform[:2, :2].T
    predicted = rotated.copy()
    predicted[:, :2] += transform[:2, 2]
    distance, ids = cKDTree(target).query(predicted, workers=1)
    n = normals[ids]
    error = np.sum((predicted-target[ids])*n, axis=1)
    good = (distance < .18) & (abs(error) < .06)
    count, ratio = int(good.sum()), float(good.mean())
    if count < 80 or ratio < .35:
        return {"accepted": False, "reason": "insufficient_correspondences", "count": count, "ratio": ratio}
    j = np.column_stack([n[:, 0], n[:, 1], -n[:, 0]*rotated[:, 1]+n[:, 1]*rotated[:, 0]])[good]
    weight = np.minimum(1., .015/np.maximum(abs(error[good]), 1e-9))
    eigen = np.linalg.eigvalsh((j.T*weight) @ j / count)
    residual = float(np.median(abs(error[good])))
    accepted = eigen[0] >= .002 and residual <= .006
    return {"accepted": bool(accepted), "reason": "qualified" if accepted else "rank_or_residual_rejected",
            "count": count, "ratio": ratio, "eigenvalues": eigen.tolist(), "residual_m": residual}


def verify_depth_motion(reference, current, k, extrinsic, measured_ego_delta, dt):
    """Return fused relative ego pose or None. Inputs contain no world pose or commands."""
    prior = np.asarray(measured_ego_delta, dtype=float)
    if prior.shape != (3,) or not np.isfinite(prior).all() or not 0 < dt <= .5:
        return None, {"accepted": False, "reason": "invalid_or_stale_sensor_interval"}
    seed = vector(np.linalg.inv(matrix(prior)))
    details, proposals, clouds = [], [], []
    for stride in (6, 4):
        source, sn = cloud(reference, k, extrinsic, stride)
        target, tn = cloud(current, k, extrinsic, stride)
        forward = fit_depth_se2_clouds(source, target, tn, seed)
        reverse = fit_depth_se2_clouds(target, source, sn, prior) if forward is not None else None
        detail = {"stride": stride, "source_points": len(source), "target_points": len(target),
                  "initial_quality": quality(source, target, tn, seed), "accepted": False}
        if forward is not None and reverse is not None:
            tf = np.eye(3); tf[:2, :2] = forward[0]; tf[:2, 2] = forward[1]
            tr = np.eye(3); tr[:2, :2] = reverse[0]; tr[:2, 2] = reverse[1]
            cycle = vector(tr @ tf)
            qf, qr = quality(source, target, tn, vector(tf)), quality(target, source, sn, vector(tr))
            detail.update(forward_quality=qf, reverse_quality=qr,
                          cycle_translation_m=float(np.linalg.norm(cycle[:2])), cycle_yaw_rad=abs(float(cycle[2])))
            if qf["accepted"] and qr["accepted"] and np.linalg.norm(cycle[:2]) <= .006 and abs(cycle[2]) <= .008:
                detail["accepted"] = True
                proposals.append(vector(np.linalg.inv(tf)))
                clouds.append((source, target, tn))
        details.append(detail)
    diagnostic = {"accepted": False, "densities": details,
                  "geometry_required": True, "prior_supplies_geometry_rank": False}
    if len(proposals) != 2:
        diagnostic["reason"] = "depth_geometry_unqualified"
        return None, diagnostic
    if np.linalg.norm(proposals[0][:2]-proposals[1][:2]) > .015 or abs(wrap(proposals[0][2]-proposals[1][2])) > .02:
        diagnostic["reason"] = "density_disagreement"
        return None, diagnostic
    visual = proposals[-1]
    innovation_xy = float(np.linalg.norm(visual[:2]-prior[:2]))
    innovation_yaw = abs(wrap(visual[2]-prior[2]))
    diagnostic.update(visual_delta=visual.tolist(), sensor_delta=prior.tolist(),
                      translation_innovation_m=innovation_xy, yaw_innovation_rad=innovation_yaw)
    # Same sensor innovation bounds and blend as the v17 fusion component.
    if innovation_xy > .025+3*.004 or innovation_yaw > .04+3*.006*max(dt, .1):
        diagnostic["reason"] = "depth_sensor_innovation_rejected"
        return None, diagnostic
    fused = visual.copy()
    fused[:2] = .8*visual[:2]+.2*prior[:2]
    fused[2] = wrap(visual[2]+.65*wrap(prior[2]-visual[2]))
    posterior = quality(*clouds[-1], vector(np.linalg.inv(matrix(fused))))
    diagnostic["posterior_quality"] = posterior
    if not posterior["accepted"]:
        diagnostic["reason"] = "posterior_geometry_rejected"
        return None, diagnostic
    diagnostic.update(accepted=True, reason="measured_depth_gyro_encoder_fused", fused_delta=fused.tolist())
    return fused, diagnostic
