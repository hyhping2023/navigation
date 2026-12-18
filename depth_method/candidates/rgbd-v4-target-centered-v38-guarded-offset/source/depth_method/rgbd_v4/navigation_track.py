"""One basin measurement feeds geometry, identity and the stopped checkpoint.

Geometry and current identity have independent sources and clocks. Only the
checkpoint commits a stable reference; later observations never move it.
"""
import copy
import math
from types import SimpleNamespace

import numpy as np

from rgbdnav.contracts import transform
from .associated_surface import SurfaceMeasurement, SurfaceRegionTrack, associated_points
from .basin_front_track import front_extent_center
from .target import TargetTrack, base_points, world_points


class BasinObservationTrack(SurfaceRegionTrack):
    def __init__(self, *args):
        super().__init__(*args)
        self.aim_source = self.aim_fix = None
        self.identity_sequence = None
        self.current_complete = False
        self.identity_measurement = {}
        self.reference = None
        self.reference_mode = None
        self.current_depth_continuity = {}
        self.whole_mask_surface = None
        self._prepared = None
        self._bounds_cache = {}

    @property
    def front_reference(self):
        return self.reference if self.reference_mode == 'front_extent' else None

    def _prepare_observation(self, mask, frame, pose):
        key = id(mask)
        cached = self._bounds_cache.get(key)
        if cached is None or cached[0] is not mask:
            bounds, working = super()._prepare_observation(mask, frame, pose)
            bounds.update(raw_bounds=bounds['bounds'], raw_crop=bounds['crop'].copy(),
                          raw_complete_view=bounds['complete_view'],
                          workarea_complete=bounds['complete_view'],
                          extent_coverage=dict(available=False, reason='raw_instance_complete'
                                               if bounds['complete_view'] else 'no_complete_extent'),
                          completeness_basis='raw_instance_bounds')
            cached = (mask, bounds, working)
            self._bounds_cache[key] = cached
        return copy.deepcopy(cached[1]), cached[2]

    def _make_measurement(self):
        return self._prepared[0] if self._prepared is not None else super()._make_measurement()

    def _measure_native(self, candidate, frame, pose, detections, **kwargs):
        if self._prepared is not None and candidate is self._prepared[0]:
            return self._prepared[1]
        return super()._measure_native(candidate, frame, pose, detections, **kwargs)

    def update_native(self, frame, pose, detections, **kwargs):
        if frame.sequence <= self.last_sequence:
            return False
        self._bounds_cache = {}
        complete, partial = [], []
        for detection in detections:
            mask = np.asarray(detection.get('mask'), bool)
            score = float(detection.get('score', 0.))
            if (mask.shape != frame.rgb.shape[:2] or not np.isfinite(score) or
                    score < self.config['perception']['threshold'] or
                    mask.sum() < self.config['perception']['min_mask_pixels']):
                continue
            bounds, working = self._prepare_observation(mask, frame, pose)
            if bounds['complete_view']:
                complete.append(dict(detection, mask=working))
            else:
                partial.append(detection)
        measurement = SurfaceMeasurement(self.config, self.category, self.adapter, self.odometry)
        if self.region is not None:
            measurement.source = copy.deepcopy(self.region)
        metric = bool(complete and measurement.update_native(frame, pose, complete, **kwargs))
        partial_points = 0
        if not metric and self.region is not None and partial:
            _, cloud, _, _, _, uv, inside = self.adapter.project(frame)
            ids, pixels = np.flatnonzero(inside), np.rint(uv[inside]).astype(int)
            points = transform(cloud, self.extrinsic)
            reference = base_points(self.center()[None, :], pose)[0]
            for detection in partial:
                selected = points[ids[np.asarray(detection['mask'])[pixels[:, 1], pixels[:, 0]]]]
                close = (np.isfinite(selected).all(axis=1) &
                         (np.linalg.norm(selected[:, :2] - reference[:2], axis=1)
                          <= self.p['instance_association_radius_m']))
                partial_points = max(partial_points, int(close.sum()))
        if metric:
            self.aim_source, self.aim_fix = copy.deepcopy(measurement.source), copy.deepcopy(measurement.fix)
        self._prepared = measurement, metric
        try:
            committed = super().update_native(frame, pose, detections, **kwargs)
        finally:
            self._prepared = None
            self._bounds_cache = {}
        associated = partial_points >= self.p['minimum_depth_points']
        if metric or associated:
            self.identity_seen_s, self.identity_sequence = float(frame.time_s), int(frame.sequence)
            self.current_complete = metric
        self.identity_measurement = dict(sequence=frame.sequence, time_s=frame.time_s,
            valid=bool(metric or associated), complete=metric, partial=associated,
            partial_associated_depth_points=partial_points,
            geometry_source_time_s=None if self.aim_fix is None else self.aim_fix['time_s'],
            geometry_timestamp_restamped=False)
        if self.reference is None and metric:
            self.whole_mask_surface = measurement.whole_mask_surface
        return committed

    def commit_checkpoint_reference(self, model, source):
        """Return a complete reference, or leave the previous state untouched.

        The original mask/ray point is an explicit frozen fallback when the
        measured front extent is unavailable. It is not a fitted-front claim.
        """
        if (source is None or self.fix is None or self.aim_fix is None or
                source['sequence'] != self.fix['sequence'] or
                source['sequence'] != self.aim_fix['sequence']):
            return None
        points = np.asarray(source['points'])
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < self.p['minimum_depth_points']:
            return None
        reference, mode = None, 'stopped_mask_depth'
        whole = self.whole_mask_surface
        if model is not None and whole is not None and whole['sequence'] == source['sequence']:
            reference = front_extent_center(whole['points'], points, model,
                self.op['edge_max_residual_m'], self.p['minimum_depth_points'], self.op['edge_min_span_m'])
        if reference is not None:
            mode = 'front_extent'
            samples = points[np.abs((points - model['point']) @ model['normal'])
                             <= self.op['edge_max_residual_m']]
        else:
            reference = dict(point=self.aim_source['point'].copy(), depth_points=len(points))
            samples = points
        reference.update(anchor=source['anchor'], pose=source['pose'].copy(),
                         sequence=source['sequence'], time_s=source['time_s'],
                         surface_samples=samples.copy(), fix=copy.deepcopy(self.aim_fix),
                         raw_ray_point_base=self.aim_source['point'].copy())
        kind = ('same_frame_masked_depth_front_plane_extent_midpoint' if mode == 'front_extent'
                else 'stopped_complete_mask_depth_reference')
        reference['fix'].update(source_point_base=reference['point'].copy(), source_kind=kind,
            center=world_points(reference['point'][None, :],
                                self.odometry.source_pose(source['anchor'], source['pose']))[0])
        self.reference, self.reference_mode = reference, mode
        return dict(source_sequence=source['sequence'], source_time_s=source['time_s'],
                    point_base=reference['point'].tolist(), center_definition=kind,
                    reference_mode=mode, depth_points=reference['depth_points'],
                    span_m=reference.get('span_m'), geometry_timestamp_restamped=False,
                    free_space_authority=False)

    def center(self):
        r = self.reference
        if r is None:
            return super().center()
        return world_points(r['point'][None, :], self.odometry.source_pose(r['anchor'], r['pose']))[0]

    def live(self, pose, stamp):
        r = self.reference
        if r is None and self.aim_source is not None:
            r = dict(self.aim_source, fix=self.aim_fix)
        if r is None:
            return super().live(pose, stamp)
        center = (self.center() if self.reference is not None else
                  world_points(r['point'][None, :], self.odometry.source_pose(r['anchor'], r['pose']))[0])
        owner = SimpleNamespace(fix=r['fix'], p=self.p, config=self.config, adapter=self.adapter,
                                rgb_from_base=self.rgb_from_base, center=lambda: center)
        result = TargetTrack.live(owner, pose, stamp)
        pixel, rgb = result.get('pixel'), self.config['development']['rgb']
        visible = bool(pixel is not None and 0 <= pixel[0] < rgb['width'] and 0 <= pixel[1] < rgb['height'])
        age = math.inf if self.identity_seen_s is None else stamp - self.identity_seen_s
        result.update(valid=bool(visible and 0 <= age <= self.p['local_source_age_s'] and
                                0 <= result.get('source_age_s', math.inf) <= self.p['transit_memory_s']),
                      identity_age_s=age, identity_source_sequence=self.identity_sequence,
                      current_complete=self.current_complete, center_source=r['fix']['source_kind'],
                      geometry_reference_scope='same_target_mission_memory',
                      geometry_reference_max_age_s=self.p['transit_memory_s'],
                      geometry_timestamp_restamped=False, reference_mode=self.reference_mode,
                      region_center_world=None if self.region is None else self.center().tolist())
        return result

    def live_with_depth(self, frame, pose):
        result = self.live(pose, frame.time_s)
        semantic = dict(source_sequence=result.get('identity_source_sequence'),
                        age_s=result.get('identity_age_s'),
                        evidence='actual_current_same_instance_semantic_RGBD', valid=bool(result.get('valid')))
        result.update(semantic_identity=semantic, identity_source_kind='actual_current_same_instance_semantic_RGBD')
        self.current_depth_continuity = dict(sequence=frame.sequence, time_s=frame.time_s,
            valid=False, reason='not_required_with_current_semantic_identity', geometry_timestamp_restamped=False)
        if result.get('valid') or self.reference is None:
            return result
        ref, rgb, pixel = self.reference, self.config['development']['rgb'], result.get('pixel')
        age = frame.time_s - frame.depth_time_s
        if (pixel is None or not (0 <= pixel[0] < rgb['width'] and 0 <= pixel[1] < rgb['height']) or
                not 0 <= result.get('source_age_s', math.inf) <= self.p['transit_memory_s'] or
                not 0 <= age <= self.config['camera']['max_sync_error_s'] + 1e-9):
            self.current_depth_continuity['reason'] = 'reference_or_current_registered_depth_not_available'
            return result
        seeds = base_points(world_points(ref['surface_samples'],
                           self.odometry.source_pose(ref['anchor'], ref['pose'])), pose)
        if len(seeds) < self.p['minimum_depth_points']:
            self.current_depth_continuity['reason'] = 'no_measured_basin_surface_samples'
            return result
        _, cloud, _, _, _, _, _ = self.adapter.project(frame)
        points = transform(cloud, self.extrinsic)
        matched = associated_points(points[np.isfinite(points).all(axis=1)], seeds, self.op['region_update_limit_m'])
        valid = len(matched) >= self.p['minimum_depth_points']
        witness = dict(valid=valid, sequence=int(frame.sequence), time_s=float(frame.depth_time_s),
            semantic_source_sequence=semantic['source_sequence'], semantic_source_age_s=semantic['age_s'],
            geometry_source_sequence=ref['sequence'], geometry_source_time_s=ref['time_s'],
            matched_depth_points=len(matched), minimum_depth_points=self.p['minimum_depth_points'],
            measured_source_samples=len(seeds), maximum_3d_distance_m=self.op['region_update_limit_m'],
            reason='current_registered_depth_matches_original_measured_basin_surface',
            geometry_timestamp_restamped=False, semantic_timestamp_restamped=False, free_space_authority=False)
        self.current_depth_continuity = witness
        result['current_depth_continuity'] = witness
        if valid:
            result.update(valid=True, identity_source_kind='current_registered_depth_on_original_basin_surface',
                          identity_source_sequence=int(frame.sequence), identity_source_time_s=float(frame.depth_time_s),
                          identity_age_s=float(age), current_complete=False)
        return result

    def diagnostics(self):
        result = super().diagnostics()
        r = self.reference
        summary = None if r is None else dict(sequence=r['sequence'], time_s=r['time_s'],
            reference_mode=self.reference_mode, center_definition=r['fix']['source_kind'],
            point_base=r['point'].tolist(), raw_ray_point_base=r['raw_ray_point_base'].tolist(),
            span_m=r.get('span_m'), depth_points=r['depth_points'],
            geometry_timestamp_restamped=False, free_space_authority=False)
        result.update(current_identity_measurement=self.identity_measurement,
            aim_source_sequence=None if self.aim_fix is None else self.aim_fix['sequence'],
            aim_source_time_s=None if self.aim_fix is None else self.aim_fix['time_s'],
            route_geometry_changes_only_at_stopped_checkpoints=True,
            checkpoint_reference=summary, front_reference=summary if self.reference_mode == 'front_extent' else None,
            current_depth_continuity=self.current_depth_continuity.copy())
        return result
