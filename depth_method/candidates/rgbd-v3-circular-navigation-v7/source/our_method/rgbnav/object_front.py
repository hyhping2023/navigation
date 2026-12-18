"""Object-relative front poses from semantic surfaces and RGB-predicted depth.

No world axes, simulator object transforms, or demonstration endpoints enter
this module. A vertical facade is fitted in XY; a horizontal basin/cooktop
cannot supply the approach normal. Repeated stationary frames do not establish
the multi-view baseline required for arrival.
"""
from collections import deque
import math
import numpy as np
from scipy.ndimage import binary_erosion
from .geometry import masked_points


def angle_difference(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


def vertical_planes(points, settings):
    """Deterministic RANSAC, with physical width/height and residual checks."""
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < settings['min_plane_points']:
        return []
    if len(points) > 1200:
        points = points[np.linspace(0, len(points)-1, 1200).astype(int)]
    rng = np.random.default_rng(37)
    planes = []
    remaining = points.copy()
    for _ in range(2):
        if len(remaining) < settings['min_plane_points']:
            break
        pairs = rng.integers(len(remaining), size=(128, 2))
        delta = remaining[pairs[:, 1], :2]-remaining[pairs[:, 0], :2]
        lengths = np.linalg.norm(delta, axis=1)
        valid = lengths > settings['min_plane_width_m']*.6
        if not valid.any():
            break
        normals = np.column_stack((-delta[valid, 1], delta[valid, 0]))/lengths[valid, None]
        offsets = np.sum(normals*remaining[pairs[valid, 0], :2], axis=1)
        residuals = abs(remaining[:, :2]@normals.T-offsets)
        counts = (residuals < settings['plane_inlier_m']).sum(axis=0)
        index = int(np.argmax(counts))
        inliers = residuals[:, index] < settings['plane_inlier_m']
        if inliers.sum() < settings['min_plane_points']:
            break
        for _ in range(2):
            xy = remaining[inliers, :2]
            center = np.mean(xy, axis=0)
            _, vectors = np.linalg.eigh((xy-center).T@(xy-center)/len(xy))
            normal = vectors[:, 0]
            offset = float(normal@center)
            inliers = abs(remaining[:, :2]@normal-offset) < settings['plane_inlier_m']
            if inliers.sum() < settings['min_plane_points']:
                break
        surface = remaining[inliers]
        tangent = np.array([-normal[1], normal[0]])
        width = float(np.ptp(np.quantile(surface[:, :2]@tangent, [.05, .95])))
        height = float(np.ptp(np.quantile(surface[:, 2], [.05, .95])))
        residual = float(np.sqrt(np.mean((surface[:, :2]@normal-offset)**2)))
        if (len(surface) >= settings['min_plane_points'] and width >= settings['min_plane_width_m']
                and height >= settings['min_plane_height_m'] and residual <= settings['max_plane_rmse_m']):
            planes.append(dict(normal=normal, offset=offset, points=surface, width_m=width,
                height_m=height, rmse_m=residual, inlier_fraction=float(inliers.sum()/len(points))))
        remaining = remaining[~inliers]
    return planes


def fit_front(detection, geometry, intrinsics, settings):
    """Use explicit front/support masks, never an unlabelled largest plane."""
    mask = np.asarray(detection['mask'], bool)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    # Vertical truncation is normal for a tall fridge at robot-camera height.
    # The ground-plane center needs the full left/right extent, not the roof.
    complete = bool(cols.min() > 3 and cols.max() < mask.shape[1]-4)
    target = masked_points(geometry.depth_m, binary_erosion(mask, iterations=2), intrinsics,
        geometry.map_from_camera, .15, 4., stride=5)
    if len(target) < 25:
        return None
    target_center = np.median(target[:, :2], axis=0)
    camera = geometry.map_from_camera[:2, 3]
    candidates = []
    for region in detection.get('front_regions', []):
        if region.get('kind') not in ('object_front', 'support_facade'):
            continue
        points = masked_points(geometry.depth_m, binary_erosion(region['mask'], iterations=2),
            intrinsics, geometry.map_from_camera, .15, 4., stride=5)
        points = points[(points[:, 2] > .15) & (points[:, 2] < 2.2)]
        for plane in vertical_planes(points, settings):
            normal = plane['normal'].copy(); offset = plane['offset']
            if normal@camera-offset < 0:
                normal = -normal; offset = -offset
            gap = abs(float(normal@target_center-offset))
            if gap > settings['max_target_facade_gap_m']:
                continue
            tangent = np.array([-normal[1], normal[0]])
            # A support cabinet can be wider than the sink/cooktop: its plane
            # supplies orientation; the target footprint supplies the axis.
            extent = plane['points'] if region['kind'] == 'object_front' else target
            lo, hi = np.quantile(extent[:, :2]@tangent, [.05, .95])
            center = normal*offset+tangent*(lo+hi)*.5
            view = camera-center; view /= max(np.linalg.norm(view), 1e-9)
            incidence = float(normal@view)
            if incidence < settings['min_front_view_cosine']:
                continue
            # Projected target center must lie within the observed facade.
            surface_lo, surface_hi = np.quantile(plane['points'][:, :2]@tangent, [.02, .98])
            if not surface_lo-.08 <= tangent@center <= surface_hi+.08:
                continue
            quality = (plane['inlier_fraction']*min(1., plane['width_m']/.35)
                *math.exp(-gap/.5)*float(region.get('score', 1.)))
            candidates.append(dict(center_xy=center, normal_xy=normal,
                camera_xy=camera.copy(), base_xy=geometry.map_from_base[:2, 3].copy(),
                quality=quality, center_complete=complete, source=region['kind'],
                plane_rmse_m=plane['rmse_m'], support_width_m=plane['width_m'],
                support_height_m=plane['height_m'], incidence_cosine=incidence))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c['quality'], reverse=True)
    chosen = candidates[0]
    angle = math.atan2(chosen['normal_xy'][1], chosen['normal_xy'][0])
    chosen['ambiguous'] = any(c['quality'] > chosen['quality']*.85 and
        abs(angle_difference(math.atan2(c['normal_xy'][1], c['normal_xy'][0]), angle)) > .4
        for c in candidates[1:])
    return chosen


class FrontPoseMemory:
    def __init__(self, settings):
        self.settings = settings
        self.samples = deque(maxlen=48)
        self.last_rejection = None
        self.last_attempt_s = None
        self.verified = None

    def add(self, sample, time_s):
        if self.last_attempt_s is not None and time_s <= self.last_attempt_s:
            raise ValueError('Front pose observations require increasing timestamps')
        self.last_attempt_s = float(time_s)
        if sample is None:
            self.last_rejection = 'no_semantic_vertical_front'
            return
        if self.samples and time_s <= self.samples[-1]['time_s']:
            raise ValueError('Front pose observations require increasing timestamps')
        self.samples.append(dict(sample, time_s=float(time_s)))
        self.last_rejection = 'ambiguous_front_planes' if sample['ambiguous'] else None

    def estimate(self, time_s, *, provisional=False):
        result=self._estimate(time_s,provisional=True)
        if result is not None and result['geometry_ready'] and result['center_complete']:
            self.verified={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in result.items()}
            self.verified['verified_at_s']=result['last_seen_s']
        saved=self.verified;s=self.settings
        if (s.get('allow_partial_reconfirmation',False) and saved is not None and self.samples
                and time_s-saved['verified_at_s']<=s.get('verified_memory_s',60.)):
            latest=self.samples[-1]
            normal=saved['normal_xy'];center=saved['center_xy']
            def matches(p):
                return (not p['ambiguous'] and p['source']==saved['source']
                    and p['normal_xy']@normal>=math.cos(s['max_normal_spread_rad'])
                    and abs(float(normal@(p['center_xy']-center)))<=s.get('partial_plane_tolerance_m',.08))
            if result is None or not result['ready']:
                # A static, verified landmark remains usable for planning
                # through temporary occlusion. Fresh compatible surfaces gate
                # arrival separately; losing a partial centroid must not move
                # the stored axis or erase it after twenty seconds.
                consistent=matches(latest)
                if latest['center_complete']:
                    consistent=consistent and np.linalg.norm(latest['center_xy']-center)<=s['max_center_spread_m']
                result={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in saved.items()}
                result.update(center_complete=latest['center_complete'],center_source='verified_full_extent_with_current_partial_plane',
                    geometry_ready=True,last_seen_s=latest['time_s'],
                    latest_surface_consistent=consistent,anchor_age_s=time_s-saved['verified_at_s'],
                    observation_times_s=[p['time_s'] for p in self.samples if matches(p)
                        and (not p['center_complete'] or np.linalg.norm(p['center_xy']-center)<=s['max_center_spread_m'])],
                    ready=bool(consistent and latest['time_s']==self.last_attempt_s and time_s-latest['time_s']<=s['pose_freshness_s']))
        return result if result is not None and (provisional or result['ready']) else None

    def _estimate(self, time_s, *, provisional=False):
        s = self.settings
        recent = [p for p in self.samples if time_s-p['time_s'] <= s['memory_s'] and not p['ambiguous']]
        if not recent:
            return None
        # Anchor at the newest observation; an old, previously dominant plane
        # cannot override a contradictory current facade indefinitely.
        latest = recent[-1]
        normal = latest['normal_xy']
        full = [p for p in recent if p['center_complete'] and p['normal_xy']@normal >= math.cos(s['association_angle_rad'])]
        anchor = full[-1] if full else latest
        selected = [p for p in recent if p['normal_xy']@normal >= math.cos(s['association_angle_rad'])
            and np.linalg.norm(p['center_xy']-anchor['center_xy']) < s['association_center_m']]
        if not selected:
            return None
        weights = np.array([max(.01, p['quality']) for p in selected])
        normals = np.array([p['normal_xy'] for p in selected])
        normal = np.average(normals, axis=0, weights=weights); normal /= np.linalg.norm(normal)
        centered = [p for p in selected if p['center_complete']] or selected
        center = np.median([p['center_xy'] for p in centered], axis=0)
        deviation = np.arccos(np.clip(normals@normal, -1., 1.))
        cameras = np.array([p['base_xy'] for p in centered])
        baseline = float(np.max(np.linalg.norm(cameras[:, None]-cameras[None, :], axis=2)))
        spread = float(np.max(np.std([p['center_xy'] for p in centered], axis=0)))
        span = centered[-1]['time_s']-centered[0]['time_s']
        geometry_ready = bool(len(centered) >= 2 and all(p['center_complete'] for p in centered)
            and span >= s['confirmation_span_s']-1e-8
            and baseline >= s['min_view_baseline_m'] and float(np.max(deviation)) <= s['max_normal_spread_rad']
            and spread <= s['max_center_spread_m'])
        ready = bool(geometry_ready and latest['center_complete'] and latest['time_s'] == self.last_attempt_s
            and time_s-latest['time_s'] <= s['pose_freshness_s'])
        result = dict(center_xy=center, normal_xy=normal,
            heading_rad=math.atan2(-normal[1], -normal[0]), ready=ready, geometry_ready=geometry_ready,
            view_baseline_m=baseline, normal_spread_rad=float(np.max(deviation)),
            center_spread_m=spread, last_seen_s=latest['time_s'], observations=len(selected),
            observation_times_s=[p['time_s'] for p in selected], source=latest['source'],
            plane_rmse_m=latest['plane_rmse_m'], center_complete=latest['center_complete'])
        return result if ready or provisional else None


def front_errors(front, pose, preferred_distance):
    normal = front['normal_xy']; tangent = np.array([-normal[1], normal[0]])
    delta = np.asarray(pose[:2])-front['center_xy']
    direction = math.atan2(-delta[1], -delta[0])
    return dict(lateral_m=float(tangent@delta), standoff_m=float(normal@delta),
        distance_error_m=float(normal@delta-preferred_distance),
        heading_error_rad=angle_difference(float(pose[2]), front['heading_rad']),
        center_bearing_error_rad=angle_difference(direction, float(pose[2])))
