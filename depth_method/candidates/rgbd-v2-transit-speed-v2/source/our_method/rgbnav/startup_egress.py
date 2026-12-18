"""Phase-one, bounded motion through unknown *padding*, never unknown body space.

The ordinary occupied-cell margin is unchanged. Only the requirement that its
entire padding has already been observed is relaxed, within a short startup
neighborhood. Neither occupancy nor known-space evidence is rewritten.
"""
import math
import numpy as np

from .curvature_map import ArcChecker
from .ray_refinement import clip_polygon


class StartupEgressChecker(ArcChecker):
    def __init__(self, grid, anchor):
        super().__init__(grid)
        self.settings = grid.config['startup_egress']
        self.anchor = np.asarray(anchor, float).reshape(2).copy()
        self.observation = grid.config.get('startup_active_observation', {})
        self.body_query_cache = {}

    def known_body(self, poses):
        """Keep unknown cells, but prove their actual body intersection.

        A sampled ego raster can miss a submillimetre corner of the current
        physical footprint. That corner is occupied by the robot already;
        everything outside it still needs current AND independent raw C1 rays.
        Positive obstacle/RGB evidence is checked separately at full margin.
        """
        q = np.asarray(poses, float).reshape(-1, 3)
        valid = super().batch_poses(q, margin=0., require_known=True)
        refinement = getattr(self.grid, 'ray_refinement', None)
        view = getattr(refinement, 'current', None)
        if (not self.observation.get('exact_body_query') or view is None
                or abs(view.time - self.grid.time) > 1e-8):
            return valid
        prior = refinement.prior()
        a, b, c, d = self.grid.config['robot']['footprint_xy_m']
        for index in np.flatnonzero(~valid):
            key = tuple(q[index])
            if key in self.body_query_cache:
                valid[index] = self.body_query_cache[key]; continue
            cells = self.cells_under_body(q[index, :2], q[index, 2], 0.)
            if cells is None: continue
            cells = cells[~self.known[tuple(cells.T)]]
            if not len(cells): continue  # A real obstacle, not a known-space gap.
            cs, sn = np.cos(q[index, 2]), np.sin(q[index, 2])
            rotation = np.array([[cs, -sn], [sn, cs]])
            body = np.array([[a, b], [c, b], [c, d], [a, d]]) @ rotation.T + q[index, :2]
            okay = True
            for cell in cells:
                xy = self.grid.xy(cell); lo = xy - self.grid.resolution / 2; hi = xy + self.grid.resolution / 2
                polygon = body
                for normal, offset in (([1., 0.], lo[0]), ([-1., 0.], -hi[0]),
                                       ([0., 1.], lo[1]), ([0., -1.], -hi[1])):
                    polygon = clip_polygon(polygon, np.asarray(normal), offset)
                # Split the intersection into convex pieces outside the exact
                # current ego rectangle. No tolerance or area threshold carves
                # even a tiny genuinely unobserved future corner into free.
                remaining = polygon
                for normal, offset in (([1., 0.], a), ([-1., 0.], -c),
                                       ([0., 1.], b), ([0., -1.], -d)):
                    normal = view.rotation @ normal
                    offset += float(normal @ view.pose[:2])
                    outside = clip_polygon(remaining, -normal, -offset)
                    if (len(outside) and np.max(offset - outside @ normal) > 1e-10
                            and (prior is None or not view.polygon_free(outside)
                                         or not prior.polygon_free(outside))):
                        okay = False; break
                    remaining = clip_polygon(remaining, normal, offset)
                if not okay: break
            self.body_query_cache[key] = okay
            valid[index] = okay
        return valid

    def lease_reserve_safe(self, pose, previous, requested):
        """Stop before the known-space boundary, leaving replan headroom.

        This is an additional planning guard, never a relaxed braking gate.
        A zero command retains the original complete braking certificate.
        """
        from .curvature_map import advance
        from .motion_lease import discrete_motion_commands
        if not self.observation.get('joint_escape_search') or not np.any(requested): return True
        execution = self.grid.config['execution']
        commands = discrete_motion_commands(execution, previous, requested,
            execution['command_lease_s'] + 1. / execution['control_hz'])
        end = np.asarray(pose, float).copy()
        for command in commands: end = advance(end, command, 1. / execution['control_hz'])
        v, w = requested
        distance = np.sign(v) * self.observation['translation_reserve_m'] if abs(v) > 1e-9 else 0.
        angle = np.sign(w) * self.observation['rotation_reserve_rad'] if abs(w) > 1e-9 else 0.
        return self.motion(end, [distance, angle], 1.)

    def batch_poses(self, poses, *, margin=None, require_known=False, kind='move'):
        q = np.asarray(poses, float).reshape(-1, 3)
        pad = self.margin if margin is None else margin
        # Ordinary occupied-cell padding and the existing current/prior C1
        # certificates remain authoritative for all obstacle intersections.
        valid = super().batch_poses(q, margin=pad, require_known=False, kind=kind)
        valid &= self.known_body(q)
        valid &= np.linalg.norm(q[:, :2] - self.anchor, axis=1) <= self.settings['maximum_radius_m'] + 1e-9
        for index in np.flatnonzero(valid):
            cells = self.cells_under_body(q[index, :2], q[index, 2], pad)
            if cells is None:
                valid[index] = False
                continue
            unknown = ~self.known[tuple(cells.T)]
            if unknown.mean() > self.settings['maximum_unknown_padding_fraction'] + 1e-9:
                valid[index] = False
        return valid

    def pose(self, xy, yaw, kind='move'):
        valid = bool(self.batch_poses([[*xy, yaw]], kind=kind)[0])
        return valid, 'startup_body_known_and_ordinary_obstacles_checked' if valid else 'startup_egress_blocked', 0.

    def certificate(self):
        return dict(model='startup_known_body_unknown_padding_v1', anchor_xy=self.anchor.tolist(),
                    maximum_radius_m=self.settings['maximum_radius_m'], ordinary_margin_m=self.grid.motion_margin,
                    occupied_margin_m=self.margin, stop_only=self.margin<self.grid.motion_margin-1e-9,
                    maximum_unknown_padding_fraction=self.settings['maximum_unknown_padding_fraction'],
                    body_known_required=True, exact_ego_and_dual_ray_query=bool(self.observation.get('exact_body_query')),
                    occupied_padding_unchanged=True,
                    maximum_speed_m_s=self.settings['maximum_speed_m_s'])

    def rotation_clear(self, xy):
        count=int(math.ceil(2*math.pi/.03))+1
        poses=np.column_stack((np.tile(np.asarray(xy,float),(count,1)),np.linspace(-math.pi,math.pi,count)))
        if self.observation.get('efficient_route_search'):
            # Negative-only broad phase, using an exact subset of the original
            # full sweep. Passing this subset can never authorize a circle.
            if not self.batch_poses(poses[np.linspace(0,count-1,13,dtype=int)],kind='turn').all():return False
        return bool(self.batch_poses(poses,kind='turn').all())
