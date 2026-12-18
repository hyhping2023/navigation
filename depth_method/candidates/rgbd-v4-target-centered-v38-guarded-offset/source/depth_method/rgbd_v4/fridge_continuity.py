"""Retain confirmed fridge geometry and qualify it with current depth."""
import math

import numpy as np
from femto_dev.navigation import depth_surface_samples
from rgbdnav.planning import wrap

from .associated_surface import AssociatedSurfaceEdge, associated_points
from .edge_reference import fit_front_edges
from .surface_edge import StoppedEdge
from .target import base_points, world_points
from .workarea_view import WorkareaViewTrack


class FridgeDepthTrack(WorkareaViewTrack):
    def __init__(self, *args):
        super().__init__(*args)
        self.confirmed_surface = None
        self.depth_control = False
        self.depth_pose = None
        self.depth_points = np.empty((0, 3))
        self.depth_witness = {}

    def update_native(self, frame, pose, detections, **kwargs):
        committed = super().update_native(frame, pose, detections, **kwargs)
        if committed and self.surface_source and self.surface_source['sequence'] == self.fix['sequence']:
            # SurfaceRegionTrack replaces this record on later observations.
            # Keep the actual samples from the committed complete stopped pair.
            self.confirmed_surface = self.surface_source
        return committed

    def observe_depth(self, frame, pose):
        """Associate current registered surface samples with the old measured surface."""
        source = self.confirmed_surface
        live = super().live(pose, frame.time_s)
        age = frame.time_s - frame.depth_time_s
        self.depth_pose = np.asarray(pose, dtype=float).copy()
        self.depth_points = np.empty((0, 3))
        self.depth_witness = dict(valid=False, capture_time_s=frame.time_s,
            current_sequence=frame.sequence, current_time_s=frame.depth_time_s,
            reason='no_current_depth_support_for_confirmed_fridge')
        pixel = live.get('pixel')
        if (source is None or self.fix is None or source['category'] != self.category or
            source['sequence'] != self.fix['sequence'] or source['sequence'] > frame.sequence or
            not 0 <= frame.time_s - source['time_s'] <= self.p['transit_memory_s'] or
            not 0 <= age <= self.config['camera']['max_sync_error_s'] + 1e-9 or
            pixel is None or not 0 <= pixel[0] < self.config['development']['rgb']['width']):
            return False
        source_pose = self.odometry.source_pose(source['anchor'], source['pose'])
        seeds = base_points(world_points(source['points'], source_pose), pose)
        if len(seeds) < self.p['minimum_depth_points']:
            return False
        depth = self.adapter.project(frame)[0]
        points, _ = depth_surface_samples(depth, self.config['camera'], self.extrinsic, stride=1)
        self.depth_points = associated_points(points, seeds, self.op['region_update_limit_m'])
        self.depth_witness.update(valid=len(self.depth_points) >= 40,
            reason='current_depth_on_confirmed_fridge_surface',
            geometry_source_sequence=source['sequence'], geometry_source_time_s=source['time_s'],
            associated_points=len(self.depth_points), minimum_front_points=40,
            source_points=len(seeds), maximum_3d_distance_m=self.op['region_update_limit_m'],
            semantic_time_restamped=False, geometry_timestamp_restamped=False, free_space_authority=False)
        return self.depth_witness['valid']

    def supported_at(self, stamp):
        w = self.depth_witness
        return w.get('valid', False) and w['capture_time_s'] == stamp

    def supports_front(self, edge, stamp):
        if not self.supported_at(stamp):
            return False
        source_pose = self.depth_pose
        front = base_points(np.asarray([[*edge['point'], 0.]]), source_pose)[0, :2]
        angle = wrap(edge['yaw'] - source_pose[2])
        normal = np.array([-math.cos(angle), -math.sin(angle)])
        tangent = np.array([-normal[1], normal[0]])
        delta = self.depth_points[:, :2] - front
        close = abs(delta @ normal) <= self.op['edge_max_residual_m']
        if int(close.sum()) < 40:
            return False
        lo, hi = np.quantile(delta[close] @ tangent, [.03, .97])
        return bool(hi - lo >= self.op['edge_min_span_m'])

    def live(self, pose, stamp):
        observation = super().live(pose, stamp)
        if self.depth_control and self.supported_at(stamp) and np.array_equal(pose, self.depth_pose):
            witness = self.depth_witness
            observation.update(valid=True,
                identity_source_kind='current_registered_depth_on_original_fridge_surface',
                identity_source_sequence=witness['current_sequence'],
                identity_source_time_s=witness['current_time_s'],
                semantic_time_restamped=False, geometry_timestamp_restamped=False)
        return observation

    def diagnostics(self):
        return dict(super().diagnostics(), depth_reuse_active=self.depth_control,
                    current_fridge_depth_identity=self.depth_witness.copy())


class CurrentFridgeFront(AssociatedSurfaceEdge):
    def models(self, frame, pose, target, previous_normal):
        if not self.track.depth_control:
            return super().models(frame, pose, target, previous_normal)
        self.association = self.track.depth_witness.copy()
        if not self.track.supported_at(frame.time_s):
            return []
        region = base_points(np.asarray(target)[None, :], pose)[0]
        models = fit_front_edges(self.track.depth_points, region, [0., 0.], self.p, previous_normal)
        for model in models:
            model['surface_association'] = self.association.copy()
        return models


class ContinuedFridgeFront(StoppedEdge):
    def ready(self, stamp):
        if not self.track.depth_control:
            return super().ready(stamp)
        edge = None if self.reference is None else self.reference.current()
        return bool(edge is not None and edge['confirmations'] >= self.p['edge_confirmation_frames'] and
                    0 <= stamp - edge['time_s'] <= self.p['local_entry_reference_max_s'] and
                    self.track.supports_front(edge, stamp))

    def __init__(self, config, adapter, slam, reference_factory, track):
        super().__init__(config, adapter, slam, reference_factory)
        self.track = track
