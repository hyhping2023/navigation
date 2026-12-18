"""Taught-station RGB landmarks with metric scale from measured C1 registration.

No scene mesh, simulator depth, world pose, or numeric docking goal is accepted.
Teaching cameras are registered from their scans, then matched RGB features are
triangulated. Online SE2 reprojection refinement is independently gated against
the current scan estimate. Rejected vision falls back to that scan estimate.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from .geometry import base_from_camera, camera_intrinsics


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def matrix(pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    result = np.eye(4)
    result[:2, :2] = [[c, -s], [s, c]]
    result[:2, 3] = pose[:2]
    return result


def goal_error(pose):
    inverse = np.linalg.inv(matrix(pose))
    return np.r_[inverse[:2, 3], wrap(-pose[2])]


def project(points, pose, extrinsic, intrinsics):
    camera = matrix(pose) @ extrinsic
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    pixels = optical[:, :2] / np.maximum(optical[:, 2, None], .01)
    return pixels * np.diag(intrinsics)[:2] + intrinsics[:2, 2], optical[:, 2]


class StationVision:
    def __init__(self, config, images, poses):
        self.K = camera_intrinsics(config['camera'])
        self.extrinsic = base_from_camera(config['camera'])
        self.sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=.025)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        keypoints, descriptors = self.detect(images[0])
        self.pixels = np.asarray([k.pt for k in keypoints], float).reshape(-1, 2)
        self.points = np.empty((0, 3))
        self.descriptors = None
        self.teaching = dict(landmarks=0, pairs=[])
        if descriptors is None:
            return
        candidates = {}
        for image, pose in zip(images[1:], poses[1:]):
            if pose is None:
                self.teaching['pairs'].append(dict(accepted=False, reason='scan_registration_failed'))
                continue
            other_keys, other_desc = self.detect(image)
            matches = self.matches(descriptors, other_desc)
            if not matches:
                continue
            first = self.pixels[[m.queryIdx for m in matches]]
            second = np.asarray([other_keys[m.trainIdx].pt for m in matches])
            camera0 = matrix(poses[0]) @ self.extrinsic
            camera1 = matrix(pose) @ self.extrinsic
            baseline = float(np.linalg.norm(camera1[:3, 3] - camera0[:3, 3]))
            if baseline < .04:
                continue
            P0 = self.K @ np.linalg.inv(camera0)[:3]
            P1 = self.K @ np.linalg.inv(camera1)[:3]
            homogeneous = cv2.triangulatePoints(P0, P1, first.T, second.T).T
            finite = np.abs(homogeneous[:, 3]) > 1e-8
            xyz = homogeneous[:, :3] / np.where(finite, homogeneous[:, 3], 1.)[:, None]
            p0, z0 = project(xyz, poses[0], self.extrinsic, self.K)
            p1, z1 = project(xyz, pose, self.extrinsic, self.K)
            rays0 = xyz - camera0[:3, 3]
            rays1 = xyz - camera1[:3, 3]
            cosine = np.sum(rays0 * rays1, axis=1) / np.maximum(
                np.linalg.norm(rays0, axis=1) * np.linalg.norm(rays1, axis=1), 1e-9)
            parallax = np.arccos(np.clip(cosine, -1, 1))
            error = np.maximum(np.linalg.norm(p0-first, axis=1), np.linalg.norm(p1-second, axis=1))
            valid = finite & np.isfinite(xyz).all(1) & (z0 > .20) & (z0 < 5.) & (z1 > .20)
            valid &= (error < 1.5) & (parallax > .015)
            for index in np.flatnonzero(valid):
                key = matches[index].queryIdx
                if key not in candidates or candidates[key][0] < parallax[index]:
                    candidates[key] = (parallax[index], xyz[index])
            self.teaching['pairs'].append(dict(accepted=True, baseline_m=baseline,
                matches=len(matches), triangulated=int(valid.sum()), measured_base_pose=np.asarray(pose).tolist()))
        indices = sorted(candidates)
        self.points = np.asarray([candidates[k][1] for k in indices]).reshape(-1, 3)
        self.descriptors = descriptors[indices] if indices else None
        self.teaching['landmarks'] = len(indices)

    def detect(self, image):
        return self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)

    def matches(self, source, target):
        if source is None or target is None or len(target) < 2:
            return []
        good = [pair[0] for pair in self.matcher.knnMatch(source, target, k=2)
                if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
        # A live feature cannot provide multiple independent constraints.
        unique = {}
        for match in sorted(good, key=lambda m: m.distance):
            unique.setdefault(match.trainIdx, match)
        return list(unique.values())

    def estimate(self, image, scan_pose):
        keys, desc = self.detect(image)
        matches = self.matches(self.descriptors, desc)
        info = dict(accepted=False, reason='insufficient_visual_support', matches=len(matches))
        if len(matches) < 18:
            return np.asarray(scan_pose).copy(), info
        points = self.points[[m.queryIdx for m in matches]]
        pixels = np.asarray([keys[m.trainIdx].pt for m in matches])
        predicted, depth = project(points, scan_pose, self.extrinsic, self.K)
        select = (np.linalg.norm(predicted-pixels, axis=1) < 35.) & (depth > .15)
        if select.sum() < 18:
            return np.asarray(scan_pose).copy(), info
        points, pixels = points[select], pixels[select]
        def residual(pose):
            return (project(points, pose, self.extrinsic, self.K)[0]-pixels).ravel()
        fit = least_squares(residual, scan_pose, loss='huber', f_scale=1.5,
                            max_nfev=25, diff_step=1e-4)
        errors = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
        inliers = errors < 2.5
        if inliers.sum() < 18:
            info.update(reason='visual_outliers', inliers=int(inliers.sum()))
            return np.asarray(scan_pose).copy(), info
        points, pixels = points[inliers], pixels[inliers]
        fit = least_squares(residual, fit.x, loss='huber', f_scale=1., max_nfev=20)
        error = residual(fit.x).reshape(-1, 2)
        correction = fit.x - scan_pose
        correction[2] = wrap(correction[2])
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        condition = float(singular[0]/max(singular[-1], 1e-9))
        std = np.sqrt(np.maximum(0., np.diag(np.linalg.pinv(fit.jac.T@fit.jac)))) * max(1., float(np.std(error)))
        spread = np.ptp(pixels, axis=0)
        rmse = float(np.sqrt(np.mean(error**2)))
        accepted = bool(fit.success and rmse < 2. and spread[0] > 80 and spread[1] > 50
            and condition < 150 and max(std[:2]) < .025 and std[2] < .025
            and np.linalg.norm(correction[:2]) < .06 and abs(correction[2]) < .10)
        info.update(accepted=accepted, reason='visual_reprojection' if accepted else 'visual_quality_gate',
            inliers=len(points), rmse_px=rmse, condition=condition, approximate_std=std.tolist(),
            correction=correction.tolist(), visual_pose=fit.x.tolist(), pixel_spread=spread.tolist())
        # Fixed weight is a pilot heuristic, not a calibrated covariance filter.
        return (np.asarray(scan_pose) + .8*correction if accepted else np.asarray(scan_pose).copy()), info
