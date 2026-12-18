"""Explicit nominal two-plane navigation. Green cells are planning-free.

This is a different geometry contract from full-height volume certification:
only the two selected planes participate in planning and motion checks.
"""
from collections import OrderedDict
from types import SimpleNamespace
import math
from time import perf_counter
import numpy as np

from femto_dev.stage2_body import LayeredBodyChecker
from femto_dev.stage2_evidence import PersistentEvidenceMap
from rgbdnav.contracts import base_from_optical, pose_matrix, transform
from rgbdnav.planning import advance, wrap
from .body_model import BodyModel
from .contracts import Version

REVISION = 'rgbd-v2-two-plane-dev-v1'


def enabled(config):
    return config['development']['stage2_navigation'].get('depth_v2', {}).get('backend_mode') == 'two_plane'


def apply_contract(config):
    nav = config['development']['stage2_navigation']
    v2 = nav['depth_v2']; p = v2['two_plane']
    heights = np.asarray(p['heights_m'], float)
    if (p.get('revision') != REVISION or heights.shape != (2,) or
            not np.isfinite(heights).all() or not 0 < heights[0] < heights[1] < 1.15 or
            p.get('green_cells_are_free') is not True or p.get('unknown_is_free') is not False or
            p.get('geometry') != 'nominal_ray_plane_intersection' or
            p.get('startup_rotation_assumed_clear') is not True or
            p.get('full_height_fallback') is not False):
        raise ValueError('Explicit nominal two-plane and clear-start contract required')
    if (p.get('resolution_m') not in (.025, .05) or
            not 0 < p.get('memory_s', 0) <= 120 or
            not 0 < p.get('surface_edge_m', 0) <= .04 or
            not 0 < p.get('surface_depth_jump_m', 0) <= .02):
        raise ValueError('Invalid two-plane mapping parameters')
    from .surface_slices import validate
    validate(p.get('surface_slices', {}))
    if v2.get('require_full_padded_height') is not False:
        raise ValueError('Do not describe two planes as a full-height certificate')
    if any(v2.get(k, {}).get('enabled', False) for k in
           ('traversability', 'height_slices', 'ray_free_space', 'verified_start', 'departure_baseline')):
        raise ValueError('Two-plane backend cannot silently combine old volume-proof backends')
    if config['robot']['obstacle_margin_m'] != .04:
        raise ValueError('Retain the horizontal body margin')
    base = config['robot']['collision_boxes_base'][0]
    top = base['center'][2] + base['size'][2]/2
    base['center'][2] = (top+.02)/2; base['size'][2] = top-.02
    for height, box in zip(heights, config['robot']['collision_boxes_base']):
        if not box['center'][2]-box['size'][2]/2 <= height <= box['center'][2]+box['size'][2]/2:
            raise ValueError('Each selected plane must intersect its corresponding body')
    # Two slots only. z_resolution is storage spacing, NOT an occupied slab.
    dz = float(heights[1]-heights[0]); low = float(heights[0]-dz/2)
    config['mapping'].update(representation='two_exact_horizontal_planes',
        resolution_m=p['resolution_m'], z_resolution_m=dz, z_min_m=low,
        z_max_m=low+2*dz, free_age_s=p['memory_s'], obstacle_pixel_stride=1)
    nav['evidence'].update(local_history_queries=False, query_local_current_frame_free=False,
                           structure_max_age_s=p['memory_s'])
    config['development']['startup'].update(
        initial_full_rotation_clearance_guaranteed_by_protocol=True,
        minimum_observed_azimuth_fraction=.35)
    return config


def plane_intersections(depth, camera, world_from_camera, heights, edge_m=.04, jump_m=.02):
    """Same nominal rule as the reviewed HTML; all valid pixels participate."""
    d = np.asarray(depth, float)
    v, u = np.indices(d.shape)
    k = np.asarray(camera['K']); offset = camera['pixel_center_offset']
    valid = np.isfinite(d) & (d >= camera['depth_min_m']) & (d <= camera['depth_max_m'])
    safe = np.where(valid, d, 0.)
    optical = np.stack(((u+offset-k[0, 2])*safe/k[0, 0],
                        (v+offset-k[1, 2])*safe/k[1, 1], safe), axis=-1)
    world = transform(optical.reshape(-1, 3), world_from_camera).reshape(*d.shape, 3)
    origin = world_from_camera[:3, 3]; pts = world[valid]
    edge_pairs = []
    for axis in (0, 1):
        first = [slice(None), slice(None)]; last = first.copy()
        first[axis], last[axis] = slice(None, -1), slice(1, None)
        first, last = tuple(first), tuple(last)
        a, b = world[first], world[last]
        linked = (valid[first] & valid[last] &
                  (abs(safe[first]-safe[last]) <= jump_m) &
                  (np.sum((a-b)**2, axis=-1) <= edge_m**2))
        edge_pairs.append((a[linked], b[linked]))
    result = []
    for h in heights:
        dz = pts[:, 2]-origin[2]
        t = np.divide(h-origin[2], dz, out=np.full(len(pts), np.nan), where=abs(dz)>1e-14)
        crossed = (t > 1e-10) & (t < 1-1e-10)
        free = origin+(pts[crossed]-origin)*t[crossed, None]
        occupied = [pts[abs(pts[:, 2]-h) <= 1e-10]]
        for a, b in edge_pairs:
            hit = (np.minimum(a[:, 2], b[:, 2]) <= h) & (np.maximum(a[:, 2], b[:, 2]) >= h)
            aa, bb = a[hit], b[hit]; dz = bb[:, 2]-aa[:, 2]
            alpha = np.divide(h-aa[:, 2], dz, out=np.full(len(aa), .5), where=abs(dz)>1e-14)
            occupied.append(aa+(bb-aa)*alpha[:, None])
        result.append((free, np.concatenate(occupied)))
    return result


class TwoPlaneMap(PersistentEvidenceMap):
    """Causal SLAM-source replay, with two 2D grids and no 3D proof index."""
    def __init__(self, config, slam=None):
        super().__init__(config, slam)
        self.plane_settings = config['development']['stage2_navigation']['depth_v2']['two_plane']
        self.z = np.asarray(self.plane_settings['heights_m'], float)
        if self.occupied.shape[2] != 2:
            raise ValueError('Two-plane storage must have exactly two layers')
        self.hit_at = np.full_like(self.free_at, -np.inf)
        self.evidence_revision = 0
        self.mapping_wall_s = 0.; self.mapping_frames = 0
        # A fixed camera and planar SLAM leave ray/height intersections in the
        # base frame unchanged. Cache pixel membership, not invented free area.
        v,u = np.indices((self.camera['height'],self.camera['width']))
        k=np.asarray(self.camera['K']); offset=self.camera['pixel_center_offset']
        optical=np.stack(((u+offset-k[0,2])/k[0,0],(v+offset-k[1,2])/k[1,1],np.ones_like(u)),axis=-1)
        extrinsic=base_from_optical(self.camera)
        self.base_ray=optical@extrinsic[:3,:3].T; self.camera_origin=extrinsic[:3,3]
        self.plane_depths=[]; self.plane_xy=[]
        for height in self.z:
            d=np.divide(height-self.camera_origin[2],self.base_ray[:,:,2],
                out=np.full(v.shape,np.nan),where=abs(self.base_ray[:,:,2])>1e-14)
            self.plane_depths.append(d)
            self.plane_xy.append(self.camera_origin[:2]+self.base_ray[:,:,:2]*d[:,:,None])
        self.plane_source_cache=OrderedDict(); self.plane_cache_bytes=0
        self.plane_cache_hits=0; self.plane_cache_misses=0
        self.plane_cache_limit=128*1024*1024
        self.surface_settings = self.plane_settings.get('surface_slices', {})
        self.surface_segment_cache = {}
        self._surface_last_segments = None
        self._surface_current_sequence = None

    def integrate(self, frame, pose):
        # PersistentEvidenceMap replays immutable sources after a graph change.
        # Only the final map is queried. Defer expiry/statistics scans during
        # that replay, while preserving all pixel writes, times and revisions.
        if not self.surface_settings:
            return super().integrate(frame, pose)
        self._surface_current_sequence = frame.sequence
        try:
            return super().integrate(frame, pose)
        finally:
            self._surface_current_sequence = None

    def _surface_intersections(self, depth, sequence, stamp):
        from .surface_slices import extract
        key = (int(sequence), float(stamp))
        cached = self.plane_source_cache.get(key)
        if cached is not None:
            self.plane_source_cache.move_to_end(key); self.plane_cache_hits += 1
            self._surface_last_segments = self.surface_segment_cache[key]
            return cached
        self.plane_cache_misses += 1
        result, segments = extract(depth, self.base_ray, self.camera_origin, self.z,
            self.plane_depths, self.plane_settings['surface_edge_m'],
            self.plane_settings['surface_depth_jump_m'],
            self.surface_settings['mode'] == 'surface_contours')
        size = sum(mask.nbytes+hit.nbytes for mask, hit in result)+sum(s.nbytes for s in segments)
        self.plane_source_cache[key] = result; self.surface_segment_cache[key] = segments
        self._surface_last_segments = segments
        self.plane_cache_bytes += size
        while self.plane_cache_bytes > self.plane_cache_limit:
            removed_key, removed = self.plane_source_cache.popitem(last=False)
            removed_segments = self.surface_segment_cache.pop(removed_key)
            self.plane_cache_bytes -= sum(mask.nbytes+hit.nbytes for mask, hit in removed)
            self.plane_cache_bytes -= sum(s.nbytes for s in removed_segments)
        return result

    def _local_intersections(self, depth, sequence, stamp):
        if self.surface_settings:
            return self._surface_intersections(depth, sequence, stamp)
        key=(int(sequence),float(stamp))
        cached=self.plane_source_cache.get(key)
        if cached is not None:
            self.plane_source_cache.move_to_end(key); self.plane_cache_hits+=1
            return cached
        self.plane_cache_misses+=1
        d=depth.astype(float); valid=d>0
        z=self.camera_origin[2]+self.base_ray[:,:,2]*d
        result=[]
        for h,required in zip(self.z,self.plane_depths):
            # required/d is t in the HTML formula; preserve its endpoint eps.
            free=valid & (required>1e-10*d) & (required<(1-1e-10)*d)
            exact=valid & (abs(z-h)<=1e-10)
            occupied=[self.camera_origin[:2]+self.base_ray[exact,:2]*d[exact,None]]
            for axis in (0,1):
                first=[slice(None),slice(None)]; last=first.copy()
                first[axis],last[axis]=slice(None,-1),slice(1,None)
                first,last=tuple(first),tuple(last)
                za,zb=z[first],z[last]; da,db=d[first],d[last]
                cross=(valid[first]&valid[last]&(np.minimum(za,zb)<=h)&(np.maximum(za,zb)>=h)&
                       (abs(da-db)<=self.plane_settings['surface_depth_jump_m']))
                a=self.camera_origin+self.base_ray[first][cross]*da[cross,None]
                b=self.camera_origin+self.base_ray[last][cross]*db[cross,None]
                linked=np.sum((a-b)**2,axis=1)<=self.plane_settings['surface_edge_m']**2
                a,b=a[linked],b[linked]; dz=b[:,2]-a[:,2]
                t=np.divide(h-a[:,2],dz,out=np.full(len(a),.5),where=abs(dz)>1e-14)
                occupied.append((a+(b-a)*t[:,None])[:,:2])
            result.append((np.packbits(free.ravel()),np.concatenate(occupied)))
        size=sum(mask.nbytes+hit.nbytes for mask,hit in result)
        self.plane_source_cache[key]=result; self.plane_cache_bytes+=size
        while self.plane_cache_bytes>self.plane_cache_limit:
            _,removed=self.plane_source_cache.popitem(last=False)
            self.plane_cache_bytes-=sum(mask.nbytes+hit.nbytes for mask,hit in removed)
        return result

    def _reset_geometry(self):
        super()._reset_geometry()
        self.hit_at.fill(-np.inf); self.evidence_revision += 1

    def _integrate_measured(self, frame, pose):
        began = perf_counter()
        if frame.time_s <= self.time:
            raise ValueError('Map evidence must be strictly causal')
        if self.last_pose is not None:
            self.pose_budget += float(np.linalg.norm(pose[:2]-self.last_pose[:2]))*.01 + abs(wrap(pose[2]-self.last_pose[2]))*.001
        self.last_pose = np.asarray(pose).copy(); self.current_pose = self.last_pose.copy()
        self.time = float(frame.time_s); self.source_sequence_now = frame.sequence
        matrix = pose_matrix(pose) @ base_from_optical(self.camera)
        depth = np.asarray(frame.depth_m, np.float32).copy()
        depth[~np.isfinite(depth) | (depth < self.camera['depth_min_m']) |
              (depth > min(self.camera['depth_max_m'], self.p['integration_max_depth_m']))] = 0.
        depth.setflags(write=False)
        intersections=self._local_intersections(depth,frame.sequence,frame.time_s)
        c,s=math.cos(pose[2]),math.sin(pose[2]); rotation=np.array([[c,-s],[s,c]])
        segment_count = 0
        for layer, (free_mask, occupied_local) in enumerate(intersections):
            selected=np.unpackbits(free_mask,count=depth.size).reshape(depth.shape).astype(bool)
            free=self.plane_xy[layer][selected]@rotation.T+pose[:2]
            occupied=occupied_local@rotation.T+pose[:2]
            for points, target in ((free, self.free_at), (occupied, self.hit_at)):
                ij = self.cells(points[:, :2]); ij = ij[self.inside(ij)]
                target[ij[:, 0], ij[:, 1], layer] = self.time
            if self.surface_settings:
                from .surface_slices import segment_cells
                segments = self._surface_last_segments[layer]
                ij = segment_cells(segments@rotation.T+pose[:2], self.origin, self.resolution, self.size)
                self.hit_at[ij[:, 0], ij[:, 1], layer] = self.time
                segment_count += len(segments)
        replaying = self._surface_current_sequence is not None and frame.sequence != self._surface_current_sequence
        if replaying:
            self.archive.append((self.time, self.pose_budget, frame.sequence, np.linalg.inv(matrix), depth))
            self.revision += 1; self.evidence_revision += 1
            self.mapping_wall_s += perf_counter()-began; self.mapping_frames += 1
            return dict(replayed_source=True)
        self.occupied[:] = self.time-self.hit_at <= self.plane_settings['memory_s']
        self.archive.append((self.time, self.pose_budget, frame.sequence, np.linalg.inv(matrix), depth))
        self.archive = [s for s in self.archive if self.time-s[0] <= self.plane_settings['memory_s']]
        self.archive = self.archive[-self.evidence['maximum_sources']:]
        self.revision += 1; self.evidence_revision += 1
        self.mapping_wall_s += perf_counter()-began; self.mapping_frames += 1
        free = self.free_voxels()
        return dict(revision=self.revision, pose_budget_m=self.pose_budget,
            backend='two_exact_planes', heights_m=self.z.tolist(),
            free_cells=[int(free[:, :, i].sum()) for i in range(2)],
            occupied_cells=[int(self.occupied[:, :, i].sum()) for i in range(2)],
            green_cells_are_free=True, full_height_checked=False,
            measured_depth_error_model_retained_but_not_used_for_plane_labels=True,
            mapping_wall_s=perf_counter()-began, prior_written_to_map=False,
            plane_source_cache_bytes=self.plane_cache_bytes,plane_source_cache_limit_bytes=self.plane_cache_limit,
            plane_source_cache_hits=self.plane_cache_hits,plane_source_cache_misses=self.plane_cache_misses,
            surface_slice_mode=self.surface_settings.get('mode','original_points'),
            surface_cut_segments=segment_count,free_rule='original_pixel_ray_intersections')

    def free_voxels(self):
        return (self.time-self.free_at <= self.plane_settings['memory_s']) & ~self.occupied

    def layers(self):
        return self.free_voxels().all(2), self.occupied.any(2)

    def evidence_summary(self, points):
        points = np.asarray(points, float).reshape(-1, 3)
        cells = self.cells(points[:, :2])
        distances = abs(points[:, 2, None]-self.z)
        layer = distances.argmin(1)
        inside = self.inside(cells) & (distances.min(1) < 1e-8)
        occupied = np.zeros(len(points), bool); free = occupied.copy(); seen = occupied.copy()
        idx = (cells[inside, 0], cells[inside, 1], layer[inside])
        occupied[inside] = self.occupied[idx]; free[inside] = self.free_voxels()[idx]
        seen[inside] = np.isfinite(self.free_at[idx])
        return dict(inside=inside, occupied=occupied, free=free,
                    stale=seen & ~free & ~occupied, unseen=~seen & ~occupied)

    def fine_certified(self, keys, points, *args, **kwargs):
        # No return to the old full-volume proof chain through observation code.
        return self.evidence_summary(points)['free']

    def qualify_coarse(self, indices, evaluation_time_s=None, evaluation_budget_m=None):
        ijk = np.asarray(indices, int).reshape(-1, 3)
        valid = self.inside(ijk[:, :2]) & (ijk[:, 2] >= 0) & (ijk[:, 2] < 2)
        result = np.zeros(len(ijk), bool)
        result[valid] = self.free_voxels()[tuple(ijk[valid].T)]
        return result

    def source_eligibility(self):
        return dict(retained=len(self.archive), eligible=len(self.archive),
            minimum_measured_sources=1, source_model='nominal_static_two_plane_map',
            full_volume_evidence_required=False, nominal_budget_is_error_bound=False)


class TwoPlaneChecker(LayeredBodyChecker):
    def __init__(self, grid, settings, extra_xy=0.):
        super().__init__(grid)
        self.v2 = settings; self.mode = 'two_plane'; self.extra_xy = extra_xy
        self.body = BodyModel(self.boxes, grid.config['robot']['obstacle_margin_m'], (0., 0.))
        self.optimization = dict(sync_index_every_frame=False)
        self.refinement_enabled = False; self.sync_key = None
        self.layers = SimpleNamespace(snapshot=None, two_plane=True, checker=self)
        self.expanded = OrderedDict(); self.cache = OrderedDict()
        self.query_count = 0; self.cache_hits = 0; self.query_wall_s = 0.
        self.startup_rotation = False

    def sync(self):
        g = self.grid
        token = (g.geometry_epoch, g.revision, g.time)
        if token != self.sync_key:
            self.cache.clear(); self.sync_key = token
            self.layers.snapshot = SimpleNamespace(time_s=g.time,
                version=Version(g.geometry_epoch, g.revision, 'nominal_planes', self.body.signature))

    def _assess(self, pose, stamp):
        g = self.grid; pose = np.asarray(pose, float)
        missing, occupied = [], []
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('Finite SE2 pose required')
        rotation = np.array([[math.cos(pose[2]), -math.sin(pose[2])],
                             [math.sin(pose[2]), math.cos(pose[2])]])
        for layer, box in enumerate(self.body.boxes):
            ij = self.body.footprint_cells(box, pose, g.origin, g.resolution, self.extra_xy)
            if not g.inside(ij).all():
                return self._report(False, 'map_boundary', [], [], pose)
            xy = g.xy(ij); idx = (ij[:, 0], ij[:, 1], layer)
            hit = g.occupied[idx]
            free = stamp-g.free_at[idx] <= g.plane_settings['memory_s']
            if g.config['development']['stage2_navigation']['revision'] in ('rgbd-v4-target-centered-dev-v18','rgbd-v4-target-centered-dev-v19','rgbd-v4-target-centered-dev-v20','rgbd-v4-target-centered-dev-v21','rgbd-v4-target-centered-dev-v22','rgbd-v4-target-centered-dev-v23','rgbd-v4-target-centered-dev-v24','rgbd-v4-target-centered-dev-v25','rgbd-v4-target-centered-dev-v26','rgbd-v4-target-centered-dev-v27','rgbd-v4-target-centered-dev-v29','rgbd-v4-target-centered-dev-v30','rgbd-v4-target-centered-dev-v31','rgbd-v4-target-centered-dev-v32','rgbd-v4-target-centered-dev-v33','rgbd-v4-target-centered-dev-v34','rgbd-v4-target-centered-dev-v35','rgbd-v4-target-centered-dev-v36','rgbd-v4-target-centered-dev-v37','rgbd-v4-target-centered-dev-v38'):
                # Use the same temporal evidence as v18 route planning, at the
                # full lease horizon. No timestamp renewal or extra free cells.
                indices=np.column_stack((ij,np.full(len(ij),layer,int)))
                free=g.qualify_coarse(indices,evaluation_time_s=stamp)
            prior = np.zeros(len(ij), bool)
            if self.anchor is not None:
                # Existing fixed 0.50 m start allowance; never follows the robot.
                radius = g.config['development']['three_stage']['cleared_start_radius_m']
                corners = (np.asarray(box.center[:2]) + np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) *
                    (np.asarray(box.size[:2])/2+self.body.margin+self.extra_xy)) @ rotation.T + pose[:2]
                prior = np.linalg.norm(xy-self.anchor[:2], axis=1)+g.resolution/math.sqrt(2) <= radius
                if (np.linalg.norm(corners-self.anchor[:2], axis=1) <= radius).all(): prior[:] = True
            xyz = np.column_stack((xy, np.full(len(xy), g.z[layer])))
            occupied.extend(xyz[hit]); missing.extend(xyz[~(free | prior) & ~hit])
        valid = not occupied and not missing
        reason = ('two_plane_free' if valid else 'two_plane_measured_obstacle' if occupied else 'two_plane_unknown')
        return self._report(valid, reason, occupied, missing, pose)

    def _report(self, valid, reason, occupied, missing, pose):
        return dict(valid=valid, reason=reason, occupied_xyz=np.asarray(occupied, float).reshape(-1,3),
            missing_xyz=np.asarray(missing, float).reshape(-1,3),
            map_revision=self.grid.revision, evidence_revision=self.grid.evidence_revision,
            query_pose_se2=np.asarray(pose).tolist(), assessment_complete=True,
            assessment_mode='nominal_two_plane_footprints', full_height_checked=False)

    def assess(self, pose, refine=True, evaluation_time_s=None, evaluation_budget_m=None):
        began = perf_counter(); self.sync()
        stamp = self.grid.time if evaluation_time_s is None else float(evaluation_time_s)
        if not np.isfinite(stamp) or stamp < self.grid.time:
            raise ValueError('Current or future plane-map horizon required')
        key = (tuple(np.asarray(pose, float)), stamp, None if self.anchor is None else tuple(self.anchor))
        report = self.cache.get(key)
        if report is None:
            report = self._assess(pose, stamp); self.cache[key] = report
            if len(self.cache) > 8192: self.cache.popitem(last=False)
        else: self.cache_hits += 1
        self.query_count += 1; self.query_wall_s += perf_counter()-began
        self.last_report = report; self.last_reason = report['reason']
        return report

    assess_execution = assess
    occupancy_screen = assess

    def _with_extra(self, extra):
        key = float(extra)
        if key not in self.expanded:
            self.expanded[key] = TwoPlaneChecker(self.grid, self.v2, self.extra_xy+extra)
            if len(self.expanded) > 8: self.expanded.popitem(last=False)
        active = self.expanded[key]; active.anchor = self.anchor
        return active

    def motion(self, pose, command, duration, details=False, evaluation_time_s=None):
        pose = np.asarray(pose, float); command = np.asarray(command, float)
        if (pose.shape != (3,) or command.shape != (2,) or
                not np.isfinite([*pose, *command, duration]).all() or command[0] < 0 or duration < 0):
            raise ValueError('Finite forward two-plane motion required')
        p = self.grid.config['development']['stage2_navigation']['search']
        count = max(1, math.ceil(abs(command[0])*duration/p['sweep_translation_step_m']),
                    math.ceil(abs(command[1])*duration/p['sweep_yaw_step_rad']))
        extra = (abs(command[0])+self.body.radius*abs(command[1]))*duration/(2*count)
        active = self._with_extra(extra)
        stamp = self.grid.time+duration if evaluation_time_s is None else evaluation_time_s
        for t in np.linspace(0., duration, count+1):
            report = active.assess(advance(pose, command, t), evaluation_time_s=stamp)
            if not report['valid']:
                self.last_report = report; self.last_reason = report['reason']
                return (False, report) if details else False
        self.last_report = report; self.last_reason = report['reason']
        return (True, None) if details else True

    def certify_native_lease(self, pose, previous, requested):
        from .lease_verification import certify_native_lease
        from femto_dev.stage2_motion_limits import stage2_linear_limit
        limit = stage2_linear_limit(self.grid.config['development']['stage2_navigation'])
        requested, previous = np.asarray(requested, float), np.asarray(previous, float)
        if (requested.shape != (2,) or previous.shape != (2,) or
                not np.isfinite([requested, previous]).all() or
                not 0 <= requested[0] <= limit or abs(previous[0]) > limit or
                abs(requested[1]) > .6 or abs(previous[1]) > .6): return False
        if self.startup_rotation:
            drift = self.grid.config['development']['startup']['maximum_center_drift_m']
            if (requested[0] != 0 or abs(previous[0]) > .005 or self.anchor is None or
                    np.linalg.norm(np.asarray(pose)[:2]-self.anchor[:2]) > drift): return False
        # Preserve original low-speed coverage. Faster requested/current
        # velocities increase this interpolation bound through full braking.
        speed_bound = max(.12, abs(float(requested[0])), abs(float(previous[0])))
        extra = (speed_bound+self.body.radius*.6)/(2*self.grid.config['execution']['control_hz'])
        active = self._with_extra(extra)
        valid = certify_native_lease(active, pose, previous, requested)
        self.last_report = active.last_report
        self.last_reason = 'two_plane_lease_and_brakes' if valid else active.last_reason
        return bool(valid)

    def stats(self):
        return dict(backend_mode='two_plane', heights_m=self.grid.z.tolist(),
            green_cells_are_free=True, full_height_checked=False, full_3d_fallback=False,
            plane_queries=self.query_count, cache_hits=self.cache_hits,
            query_wall_s=self.query_wall_s, startup_rotation_assumed_clear=True,
            horizontal_margin_m=self.body.margin, reverse_allowed=False)

    def export(self):
        self.sync(); free = self.grid.free_voxels(); result = {}
        for i, name in enumerate(('base', 'upper')):
            hit = self.grid.occupied[:,:,i]
            result.update({name+'_free':free[:,:,i], name+'_occupied':hit,
                name+'_unknown':~(hit|free[:,:,i]), name+'_height_m':np.array(self.grid.z[i])})
        result.update(v2_height_projection_mode=np.array('two_exact_nominal_planes'),
            v2_full_padded_height_covered=np.array(False),
            v2_green_cells_are_planning_free=np.array(True),
            v2_start_prior_written_to_free_map=np.array(False))
        return result
