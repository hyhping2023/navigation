"""V6: revisable, confidence-gated RGB geometry and source-timed semantics.

Confidence below is a heuristic reliability weight, not a calibrated probability.
Near predictions may block motion but cannot erase an older obstacle or move a
target. Unobserved cells never become free merely because evidence gets old.
"""
from dataclasses import replace
import math
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter
from .curvature_map import CurvatureMap


def depth_reliability(depth, settings):
    depth = np.asarray(depth)
    valid = np.isfinite(depth) & (depth > 0.)
    z = np.where(valid, depth, 0.)
    near, trusted = settings['near_untrusted_m'], settings['trusted_depth_start_m']
    quality = np.interp(z, [0., near, trusted, settings['far_depth_m'], 6.],
                        [0., .2, 1., 1., .4]).astype(np.float32)
    low = minimum_filter(np.where(valid, depth, np.inf), size=3)
    high = maximum_filter(np.where(valid, depth, -np.inf), size=3)
    edge = (high-low) > settings['depth_edge_relative_jump'] * np.maximum(z, .3)
    quality[edge] *= settings['edge_reliability_multiplier']
    quality[~valid] = 0.
    return quality


def trusted_target_geometry(geometry, settings, quality=None):
    quality = depth_reliability(geometry.depth_m, settings) if quality is None else quality
    depth = geometry.depth_m.copy()
    depth[quality < settings['target_min_reliability']] = np.nan
    return replace(geometry, depth_m=depth)


class OnlineMap(CurvatureMap):
    FIELDS = CurvatureMap.FIELDS + ('free_streak', 'last_free_x', 'last_free_y',
        'last_free_yaw', 'last_free_time', 'observed_at', 'semantic_at', 'near_risk_at', 'live_guard_at')

    def reset(self):
        super().reset()
        self.revision = 0
        self.semantic_updates = 0
        self.last_semantic_source_s = None
        self.depth_quality = None
        self.cleared_total = 0

    @property
    def settings(self):
        return self.config['online_mapping']

    @property
    def motion_margin(self):
        margin = super().motion_margin
        safety = self.config.get('navigation_safety', {})
        if safety.get('enabled'):
            margin += min(safety['max_extra_margin_m'], self.uncertainty_m*safety['uncertainty_margin_fraction'])
        return float(margin)

    def layers(self):
        # No expiring override: cleared old occupancy stays cleared.
        occupied = self.log_odds >= self.params['occupied_threshold']
        recent_near = ((self.near_risk_at > 0.) &
            (self.time-self.near_risk_at <= self.settings['near_guard_age_s']))
        if self.config.get('navigation_safety', {}).get('enabled'):
            live = ((self.live_guard_at > 0.) &
                (self.time-self.live_guard_at <= self.config['navigation_safety']['live_guard_age_s']))
            occupied = occupied | live
        return self.seen > 0., occupied | recent_near

    def integrate_evidence(self, free_xy, hit_xy, time_s, pose, near_xy=None, clear_xy=None):
        """One observation, deduplicated per cell; useful for deterministic replay."""
        free_xy = np.asarray(free_xy, float).reshape(-1, 2)
        hit_xy = np.asarray(hit_xy, float).reshape(-1, 2)
        near_xy = np.asarray(near_xy if near_xy is not None else [], float).reshape(-1, 2)
        self.ensure(np.vstack((np.asarray(pose[:2])[None], free_xy, hit_xy, near_xy)))
        shape = self.seen.shape
        def flat(points):
            return np.unique(np.ravel_multi_index(self.cells(points).T, shape)) if len(points) else np.empty(0, int)
        hit, near = flat(hit_xy), flat(near_xy)
        free = np.setdiff1d(flat(free_xy), np.union1d(hit, near), assume_unique=True)
        self.time = float(time_s)
        stamp = float(time_s)+1e-5
        blocked = self.log_odds.flat[free] >= self.params['occupied_threshold']
        diverse = ((self.last_free_time.flat[free] == 0.) |
            (np.hypot(self.last_free_x.flat[free]-pose[0], self.last_free_y.flat[free]-pose[1]) >= self.settings['clear_view_translation_m']) |
            (np.abs(np.arctan2(np.sin(self.last_free_yaw.flat[free]-pose[2]), np.cos(self.last_free_yaw.flat[free]-pose[2]))) >= self.settings['clear_view_rotation_rad']))
        # A stationary burst is one view, regardless of frame rate.
        eligible = (np.ones(len(free), bool) if clear_xy is None else
                    np.isin(free, flat(np.asarray(clear_xy, float).reshape(-1, 2))))
        vote = free[diverse & eligible]
        self.free_streak.flat[vote] += 1.
        self.last_free_x.flat[vote] = pose[0]
        self.last_free_y.flat[vote] = pose[1]
        self.last_free_yaw.flat[vote] = pose[2]
        self.last_free_time.flat[vote] = stamp
        clear = (self.free_streak.flat[free] >= self.settings['clear_observations']) & eligible
        values = self.log_odds.flat[free] - self.params['free_update']
        values[blocked & ~clear] = np.maximum(values[blocked & ~clear], self.params['occupied_threshold'])
        values[clear] = np.minimum(values[clear], -1.)
        self.log_odds.flat[free] = values
        # New trusted obstacle evidence blocks immediately, including cells
        # with strongly negative old free-space evidence.
        self.log_odds.flat[hit] = np.maximum(self.params['occupied_threshold']+.1,
            self.log_odds.flat[hit]+self.params['hit_update'])
        self.free_streak.flat[hit] = 0.
        self.last_free_time.flat[hit] = 0.
        self.near_risk_at.flat[near] = stamp
        self.near_risk_at.flat[free[clear]] = 0.
        self.seen.flat[np.r_[free, hit]] = 1.
        self.observed_at.flat[np.r_[free, hit, near]] = stamp
        self.recent_evidence.flat[free] = -self.free_streak.flat[free]
        self.recent_evidence.flat[hit] = 2.
        self.evidence_time.flat[np.r_[free, hit]] = stamp
        np.clip(self.log_odds, -4., 4., out=self.log_odds)
        self._distance = None
        self.revision += 1
        cleared = int(np.count_nonzero(blocked & clear))
        self.cleared_total += cleared
        return dict(map_revision=self.revision, free_cells=len(free), hit_cells=len(hit),
                    near_guard_cells=len(near), occupancy_corrections=cleared,
                    occupancy_corrections_total=self.cleared_total)

    def update(self, geometry, time_s):
        if not geometry.tracked:
            raise ValueError('Untracked geometry cannot update the map')
        if self.revision and time_s <= self.time:
            raise ValueError('Map observations require increasing timestamps')
        depth = geometry.depth_m
        self.depth_quality = depth_reliability(depth, self.settings)
        h, w = depth.shape
        vv, uu = np.mgrid[0:h:self.params['pixel_stride'], 0:w:self.params['pixel_stride']]
        u, v = uu.ravel(), vv.ravel()
        z, quality = depth[v, u], self.depth_quality[v, u]
        valid = np.isfinite(z) & (z >= .1) & (z <= self.params['max_depth_m'])
        u, v, z, quality = u[valid], v[valid], z[valid], quality[valid]
        optical = np.column_stack(((u-self.K[0, 2])*z/self.K[0, 0],
            (v-self.K[1, 2])*z/self.K[1, 1], z))
        camera, base = geometry.map_from_camera, geometry.map_from_base
        xyz = optical@camera[:3, :3].T+camera[:3, 3]
        pose = np.r_[base[:2, 3], math.atan2(base[1, 0], base[0, 0])]
        self.ensure(np.vstack((pose[:2]+[-2, -2], pose[:2]+[2, 2], xyz[:, :2])))
        floor = np.abs(xyz[:, 2]) <= self.params['floor_tolerance_m']
        obstacle = ((xyz[:, 2] >= self.params['obstacle_min_height_m']) &
                    (xyz[:, 2] <= self.params['obstacle_max_height_m']))
        trusted = quality >= self.settings['free_min_reliability']
        safety = self.config.get('navigation_safety', {})
        safe_columns = safety.get('enabled', False)
        # Visibility at camera height does not establish clearance below it.
        ray_selection = (floor if safe_columns else (floor | obstacle)) & trusted
        endpoints = xyz[ray_selection]
        if len(endpoints):
            ray_u = u[ray_selection]/w
            t = np.linspace(.015, .97, 48)
            rays = camera[None, None, :3, 3]+(endpoints[:, None, :]-camera[None, None, :3, 3])*t[None, :, None]
            slab = (rays[:, :, 2] >= .05) & (rays[:, :, 2] <= self.params['obstacle_max_height_m'])
            free_xy = rays[slab, :2]
            pix = np.broadcast_to(ray_u[:, None], slab.shape)[slab]
            weights = np.broadcast_to(quality[ray_selection, None], slab.shape)[slab]
        else:
            free_xy, pix, weights = np.empty((0, 2)), np.empty(0), np.empty(0)
        floor_xy = xyz[floor & trusted, :2]
        hits = xyz[obstacle & (quality >= self.settings['hit_min_reliability']), :2]
        if len(hits):
            cells, counts = np.unique(self.cells(hits), axis=0, return_counts=True)
            hits = self.xy(cells[counts >= 2])
        near = xyz[obstacle & (quality < self.settings['hit_min_reliability']) &
            (z <= self.settings['near_guard_depth_m']) & (quality > .03), :2]
        if safe_columns:
            from .depth_safety import conservative_obstacles, shadow_free_points
            points = xyz[obstacle & (quality > .03) & (z <= safety['live_guard_range_m']), :2]
            guard = conservative_obstacles(points, camera[:2, 3], safety, self.resolution)
            if len(guard):
                self.ensure(guard)
                cells = self.cells(guard)
                self.live_guard_at[tuple(cells.T)] = float(time_s)+1e-5
            visible = shadow_free_points(free_xy, camera[:2, 3], guard, self.resolution)
            free_xy, pix, weights = free_xy[visible], pix[visible], weights[visible]
            floor_xy = floor_xy[shadow_free_points(floor_xy, camera[:2, 3], guard, self.resolution)]
        ray_count = len(free_xy)
        free_xy = np.vstack((free_xy, floor_xy))
        evidence = self.integrate_evidence(free_xy, hits, time_s, pose, near,
                                          clear_xy=floor_xy if safe_columns else None)
        # Semantic rays use the source observation's world coordinates, and
        # trusted depths only. The background worker preserves this tuple.
        semantic_xy = free_xy[:ray_count]
        self._semantic_samples = (self.cells(semantic_xy), pix, weights) if len(pix) else None
        ego = self._indices(self.footprint(pose[:2], pose[2]))
        self.seen[ego[:, 0], ego[:, 1]] = 1.
        self.visits[tuple(self.cells(pose[:2]))] += .1
        if self.previous_pose is not None:
            previous_xy, previous_yaw = self.previous_pose
            self.travel += float(np.linalg.norm(pose[:2]-previous_xy))
            self.yaw_travel += abs(math.atan2(math.sin(pose[2]-previous_yaw), math.cos(pose[2]-previous_yaw)))
        self.previous_pose = (pose[:2].copy(), pose[2])
        p = self.config['robust_mapping']
        self.uncertainty_m = min(p['max_uncertainty_m'], p['initial_uncertainty_m']+
            p['translation_drift_fraction']*self.travel+p['rotation_drift_m_per_rad']*self.yaw_travel)
        self.stats = dict(evidence, projected_points=len(xyz), floor_points=int(floor.sum()),
            obstacle_points=int(obstacle.sum()), observed_area_m2=float((self.seen > 0).sum()*self.resolution**2),
            grid_shape=list(self.seen.shape), persistent_evidence=True, revisable_evidence=True,
            near_depth_pixels=int(((depth < self.settings['trusted_depth_start_m']) & np.isfinite(depth)).sum()),
            trusted_depth_fraction=float((self.depth_quality >= self.settings['free_min_reliability']).mean()),
            heuristic_pose_uncertainty_m=self.uncertainty_m, effective_obstacle_margin_m=self.motion_margin,
            uncertainty_is_calibrated_probability=False, semantic_updates=self.semantic_updates)
        if safe_columns:
            self.stats.update(free_evidence_source='observed_floor_and_shadow_clipped_ground_rays',
                occupied_clearing_requires_observed_ground=True,
                live_depth_guard_cells=int(((self.live_guard_at > 0.) &
                    (self.time-self.live_guard_at <= safety['live_guard_age_s'])).sum()),
                depth_interval_lower_scale=safety['depth_lower_scale'])

    def add_semantics(self, values, source_time=None):
        if self._semantic_samples is None:
            return
        source_time = self.time if source_time is None else float(source_time)
        if source_time > self.time+1e-8:
            raise ValueError('Future semantic observation')
        cells, u, weights = self._semantic_samples
        flat = np.ravel_multi_index(cells.T, self.seen.shape)
        unique, inverse = np.unique(flat, return_inverse=True)
        bins = np.clip((u*len(values)).astype(int), 0, len(values)-1)
        count = np.bincount(inverse)
        support = np.bincount(inverse, weights=weights)/count
        value = np.bincount(inverse, weights=np.asarray(values)[bins]*weights)/np.maximum(np.bincount(inverse, weights=weights), 1e-8)
        fresh = source_time+1e-5 > self.semantic_at.flat[unique]
        unique, value, support = unique[fresh], value[fresh], support[fresh]
        if not len(unique):
            return
        old_weight = self.semantic_weight.flat[unique]
        delta = np.maximum(0., source_time-self.semantic_at.flat[unique])
        old_weight *= np.exp(-math.log(2.)*delta/self.settings['semantic_half_life_s'])
        # Bound historical inertia so a contradictory new view can revise it.
        old_weight = np.minimum(old_weight, self.settings['semantic_history_weight_cap'])
        old_value = np.divide(self.semantic_sum.flat[unique], self.semantic_weight.flat[unique],
            out=np.zeros(len(unique)), where=self.semantic_weight.flat[unique] > 0.)
        new_weight = old_weight+support
        self.semantic_sum.flat[unique] = old_value*old_weight+value*support
        self.semantic_weight.flat[unique] = new_weight
        self.semantic_at.flat[unique] = source_time+1e-5
        self.semantic_updates += 1
        self.last_semantic_source_s = source_time
        self.stats.update(semantic_updates=self.semantic_updates, last_semantic_source_s=source_time)

    def snapshot(self):
        result = super().snapshot()
        result.update({name: getattr(self, name) for name in self.FIELDS})
        result.update(map_revision=np.array(self.revision), map_time_s=np.array(self.time),
            depth_reliability=self.depth_quality if self.depth_quality is not None else np.empty((0, 0)),
            near_risk=(self.near_risk_at > 0.) & (self.time-self.near_risk_at <= self.settings['near_guard_age_s']))
        return result
