"""Track inside a reserved circular route without weakening physical clearance."""
import math
import numpy as np
from scipy import ndimage
from rgbnav.motion_lease import leased_motion_safe, discrete_motion_commands
from rgbnav.curvature_map import advance
from .geometry import CircleMap


def translation_cover(control_hz, *speeds):
    """Half a control interval bounds translation between checked poses."""
    return max((abs(float(v)) for v in speeds), default=0.) / (2 * control_hz)


def margin(circle, point, cap=.15):
    """Exact local distance to closed occupied/unknown cells minus body radius."""
    p = np.asarray(point, float)[:2]
    if not np.isfinite(p).all():
        return -math.inf
    edge = circle.origin + np.asarray(circle.shape) * circle.resolution
    result = min(cap, float(np.min(p-circle.origin))-circle.radius,
                 float(np.min(edge-p))-circle.radius)
    r = circle.radius + cap
    lo = np.maximum(0, circle.cell(p-r))
    hi = np.minimum(np.asarray(circle.shape)-1, circle.cell(p+r))
    if (hi < lo).any():
        return result
    ids = np.argwhere(circle.blocked[lo[0]:hi[0]+1, lo[1]:hi[1]+1]) + lo
    if len(ids):
        lower = circle.origin + ids * circle.resolution
        delta = np.maximum(np.maximum(lower-p, p-(lower+circle.resolution)), 0.)
        result = min(result, float(np.linalg.norm(delta, axis=1).min())-circle.radius)
    return result


def enlarged(circle, reserve):
    # Reuse the expensive distance transform and immutable cells. This changes
    # planning configuration space only; neither the map nor body is edited.
    result = object.__new__(CircleMap)
    result.__dict__ = circle.__dict__.copy()
    result.radius = circle.radius + reserve
    result.allowed = result.clearance > result.radius + result.resolution/math.sqrt(2) + 1e-9
    result.components, _ = ndimage.label(result.allowed, structure=ndimage.generate_binary_structure(2, 1))
    return result


class ReservedRoutes:
    def __init__(self, circle, reserve):
        self.base = circle
        self.reserve = reserve
        self.buffered = enlarged(circle, reserve)
        self._connector_cache=None

    def __getattr__(self, name):
        return getattr(self.buffered, name)

    def plan(self, start, goal):
        path = self.buffered.plan(start, goal)
        if path is not None or not self.base.clear(start) or not self.buffered.clear(goal):
            return path
        # A measured start can lie inside the additional tracking reserve while
        # its ORIGINAL rotation circle is clear. Connect only toward increasing
        # clearance, then use the same buffered A*. Never snap the robot/goal.
        initial = margin(self.base, start)
        if initial >= self.reserve:
            return None
        start = np.asarray(start)[:2]
        key=tuple(start)
        if self._connector_cache is None or self._connector_cache[0]!=key:
            connectors=[]
            for length in (.06, .12, .20, .30):
                for angle in np.arange(16)*math.tau/16:
                    point = start + length*np.array([math.cos(angle), math.sin(angle)])
                    if not self.buffered.clear(point) or not self.base.segment(start, point):
                        continue
                    samples = np.linspace(start, point, max(2, int(math.ceil(length/.005))+1))
                    values = np.array([margin(self.base, q) for q in samples])
                    if (np.diff(values) < -1e-6).any():
                        continue
                    connectors.append((length,point))
            # This object belongs to one immutable map revision. Reuse only
            # start-dependent geometry, never a route or a command decision.
            self._connector_cache=(key,connectors)
        candidates=[(float(length+np.linalg.norm(point-np.asarray(goal)[:2])),point)
            for length,point in self._connector_cache[1]]
        for _, point in sorted(candidates, key=lambda x:x[0])[:12]:
            tail = self.buffered.plan(point, goal)
            if tail is not None:
                return np.vstack((start, tail))
        return None


def path_deviation(pose, path):
    values = []
    for a, b in zip(path[:-1], path[1:]):
        delta = b-a
        t = np.clip((np.asarray(pose)[:2]-a)@delta/max(delta@delta, 1e-12), 0., 1.)
        values.append(np.linalg.norm(np.asarray(pose)[:2]-(a+t*delta)))
    return float(min(values, default=0.))


def reserved_lease(checker, circle, pose, previous, requested, reserve=.015):
    """Original circle at every lease/brake sample plus explicit tracking space.

    A forward-only connector out of reduced extra reserve is limited to .04m/s
    and must improve clearance. Original physical clearance is never waived.
    """
    current = margin(circle, pose)
    if current <= 0:
        return False, dict(reason='current_physical_circle_blocked', margin_m=current)
    moving = bool(abs(requested[0]) > 1e-10)
    interpolation = translation_cover(checker.grid.config['execution']['control_hz'], previous[0], requested[0])
    # Include the same inter-sample cover used below in the connector threshold.
    recovery = moving and current <= reserve + interpolation + 1e-8
    required = reserve if moving else 0.
    if recovery:
        if requested[0] < 0 or requested[0] > .04+1e-9 or abs(previous[0]) > .04+1e-9:
            return False, dict(reason='brake_before_reserve_connector', margin_m=current)
        required = max(0., current-.001)

    class Check:
        grid = checker.grid
        def batch_poses(self, poses, **kwargs):
            return np.array([circle.clear(q, required+interpolation) for q in poses])

    passed = bool(leased_motion_safe(Check(), pose, previous, requested))
    end_margin = None
    if passed and recovery:
        q = np.asarray(pose, float).copy()
        settings = checker.grid.config['execution']
        sequence = discrete_motion_commands(settings, previous, requested,
            settings['command_lease_s'] + 1/settings['control_hz'])
        for velocity in sequence:
            q = advance(q, velocity, 1/settings['control_hz'])
        end_margin = margin(circle, q)
        passed = end_margin >= current + .0005
    return passed, dict(reason='tracking_reserve_checked' if passed else 'tracking_reserve_or_connector_blocked',
        margin_m=current, required_reserve_m=required, connector=recovery,
        control_interval_cover_m=interpolation,
        connector_end_margin_m=end_margin, physical_radius_m=circle.radius,
        full_lease_and_early_brakes=True)
