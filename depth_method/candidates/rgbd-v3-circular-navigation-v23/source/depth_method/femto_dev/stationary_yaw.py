"""Bounded, measured stationary-yaw registration, independent of RGB texture.

The caller supplies a physical inter-observation yaw bound, never a commanded
pose. Coarse hypotheses share one measured cloud pair and one nearest-neighbour
index. Every refined hypothesis must pass the original geometry thresholds.
"""
import math
import numpy as np
from scipy.spatial import cKDTree


class SurfaceSamplePyramid:
    """One normal calculation, lazy exact subsets of the measured pixel grid."""
    def __init__(self, cloud, normals, good):
        self.cloud=cloud;self.normals=normals;self.good=good;self.samples={}
        self.measured_samples=int(good.sum())

    def select(self,stride):
        if stride not in self.samples:
            selected=np.zeros(self.good.shape,bool)
            selected[::stride,::stride]=self.good[::stride,::stride]
            self.samples[stride]=(self.cloud[selected],self.normals[selected])
        return self.samples[stride]


def register_stationary_depth_pair(previous,current,*,yaw_limit,seed=0.,diagnostics=None):
    info=diagnostics if diagnostics is not None else {};attempts=[]
    for stride in (6,3,1):
        source,_=previous.select(stride);target,normals=current.select(stride);trial={}
        fit=register_stationary_yaw(source,target,normals,yaw_limit=yaw_limit,seed=seed,diagnostics=trial)
        attempts.append(dict(trial,sample_stride=stride))
        info.clear();info.update(trial,sample_stride=stride,density_attempts=attempts,
            normals_computed_once_per_observation=True)
        if fit is not None:return fit
        # Dense retries address missing sample support, not a contradictory
        # measurement, a physical motion violation, or an ambiguous solution.
        if (min(previous.measured_samples,current.measured_samples)<50 or
            min(len(source),len(target))>=200 or
            trial.get('reason') in ('ambiguous_measured_yaw','invalid_surface_samples')):
            break
    return None


def register_stationary_yaw(source, target, normals, *, yaw_limit, seed=0., diagnostics=None):
    info = diagnostics if diagnostics is not None else {}
    info.clear()
    info.update(status='rejected', source_samples=len(source), target_samples=len(target),
                yaw_limit_rad=float(yaw_limit), coarse_hypotheses=0, refined_hypotheses=0)
    if (not np.isfinite(yaw_limit) or not 0 <= yaw_limit < math.pi / 2 or
            not np.isfinite(seed) or min(len(source), len(target)) < 50):
        info['reason'] = 'insufficient_samples_or_invalid_motion_bound'
        return None
    source, target, normals = (np.asarray(a, float) for a in (source, target, normals))
    if (source.ndim != 2 or source.shape[1] != 3 or target.shape != normals.shape or
            not all(np.isfinite(a).all() for a in (source, target, normals))):
        info['reason'] = 'invalid_surface_samples'
        return None
    tree = cKDTree(target)

    def correspondence(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        rotated = source.copy()
        # A positive base yaw rotates old observed points clockwise in the
        # current base frame. This is the original row-vector convention.
        rotated[:, :2] = source[:, :2] @ np.array([[c, -s], [s, c]])
        distance, ids = tree.query(rotated, k=1, workers=1)
        n = normals[ids]
        residual = ((rotated - target[ids]) * n).sum(axis=1)
        good = (distance < .18) & (np.abs(residual) < .08)
        jacobian = n[:, 0] * rotated[:, 1] - n[:, 1] * rotated[:, 0]
        # Include unmatched samples so a tiny, easy subset cannot win.
        cost = float(np.mean(np.minimum(np.abs(residual), .08) ** 2) +
                     (1. - good.mean()) * .08 ** 2)
        return residual, jacobian, good, cost

    def refine(yaw):
        info['refined_hypotheses'] += 1
        for _ in range(10):
            residual, jacobian, good, _ = correspondence(yaw)
            if good.sum() < 50 or good.mean() < .25:
                return None
            weights = np.minimum(1., .02 / np.maximum(np.abs(residual[good]), 1e-8))
            h = float((weights * jacobian[good] ** 2).sum())
            if h / good.sum() < .002:
                return None
            delta = -float((weights * jacobian[good] * residual[good]).sum()) / h
            proposal = yaw + float(np.clip(delta, -.08, .08))
            if abs(proposal) > yaw_limit + 1e-10:
                return None
            yaw = proposal
            if abs(delta) < 1e-5:
                break
        # Re-evaluate at the final angle, not at the previous iteration.
        residual, jacobian, good, cost = correspondence(yaw)
        if good.sum() < 50 or good.mean() < .25:
            return None
        weights = np.minimum(1., .02 / np.maximum(np.abs(residual[good]), 1e-8))
        if float((weights * jacobian[good] ** 2).sum()) / good.sum() < .002:
            return None
        median = float(np.median(np.abs(residual[good])))
        if median > .015:
            return None
        return dict(yaw=float(yaw), count=int(good.sum()), residual=median, cost=cost)

    count = max(1, int(math.ceil(2 * yaw_limit / .03)))
    angles = np.unique(np.r_[np.linspace(-yaw_limit, yaw_limit, count + 1),
                             0., np.clip(seed, -yaw_limit, yaw_limit)])
    coarse = []
    for yaw in angles:
        residual, jacobian, good, cost = correspondence(float(yaw))
        if good.sum() >= 50 and good.mean() >= .25:
            coarse.append((cost, abs(yaw - seed), float(yaw)))
    info['coarse_hypotheses'] = len(angles)
    if not coarse:
        info['reason'] = 'no_measured_correspondence_hypothesis'
        return None
    # Refine the best seed and the best seed outside its immediate basin.
    # Nearby seeds usually converge to the same yaw; keep work bounded.
    starts = []
    for _, _, yaw in sorted(coarse):
        if all(abs(yaw - old) >= .025 for old in starts):
            starts.append(yaw)
        if len(starts) == 4:
            break
    fits = [fit for angle in starts if (fit := refine(angle)) is not None]
    if not fits:
        info['reason'] = 'refinement_failed_original_geometry_checks'
        return None
    fits.sort(key=lambda x: (x['cost'], -x['count']))
    best = fits[0]
    if any(abs(other['yaw'] - best['yaw']) > .02 and
           other['cost'] <= best['cost'] * 1.05 + 1e-6 and
           other['count'] >= .95 * best['count'] for other in fits[1:]):
        info['reason'] = 'ambiguous_measured_yaw'
        return None
    info.update(status='accepted', yaw_rad=best['yaw'], inliers=best['count'],
                valid_fraction=best['count'] / len(source), residual_m=best['residual'])
    return best['yaw'], best['count'], best['residual']
