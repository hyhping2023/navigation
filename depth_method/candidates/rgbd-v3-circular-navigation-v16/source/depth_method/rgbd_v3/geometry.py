"""Configuration space derived from the unchanged measured ray-column map."""
import heapq
import math
import numpy as np
from scipy import ndimage


def rotation_radius(bounds, margin):
    bounds = np.asarray(bounds, float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[1] <= bounds[0]).any() or margin < 0:
        raise ValueError('Invalid physical body bounds')
    # The origin is the drive rotation centre, not the box centre.
    return float(np.linalg.norm(np.max(abs(bounds[:, :2]), axis=0) + margin))


class CircleMap:
    def __init__(self, known, occupied, origin, resolution, radius, prior=None):
        known = np.asarray(known, bool).copy()
        occupied = np.asarray(occupied, bool)
        if (known.ndim != 2 or known.shape != occupied.shape or not np.isfinite([resolution,radius]).all()
                or resolution <= 0 or radius <= 0 or not np.isfinite(origin).all()):
            raise ValueError('Invalid circular map')
        self.origin = np.asarray(origin, float)
        self.resolution = float(resolution)
        self.radius = float(radius)
        self.shape = known.shape
        ij = np.stack(np.indices(self.shape), axis=-1)
        self.centers = self.origin + (ij + .5) * resolution
        if prior is not None:
            anchor, prior_radius = prior
            # Only cells wholly in the fixed, setup-verified certificate.
            known |= np.linalg.norm(self.centers - np.asarray(anchor)[:2], axis=-1) + resolution/math.sqrt(2) <= prior_radius
        self.blocked = ~known | occupied
        padded = np.pad(~self.blocked, 1, constant_values=False)
        self.clearance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * resolution
        self.allowed = self.clearance > radius + resolution/math.sqrt(2) + 1e-9
        self.components, _ = ndimage.label(self.allowed, structure=ndimage.generate_binary_structure(2, 1))

    @classmethod
    def from_checker(cls, checker, radius):
        g = checker.grid
        known, occupied = g.layers()
        certificate = checker.v2.get('verified_start_certificate', {})
        valid = (certificate.get('verified') is True and certificate.get('fixed_at_original_start') is True
                 and certificate.get('support_verified') is True and certificate.get('radius_m') == .5
                 and certificate.get('z_bounds_m') == [.02, 1.15])
        prior = (checker.anchor, .5) if valid and checker.anchor is not None else None
        return cls(known, occupied, g.origin, g.resolution, radius, prior)

    def cell(self, point):
        return np.floor((np.asarray(point)[:2] - self.origin) / self.resolution).astype(int)

    def inside(self, cell):
        return bool((np.asarray(cell) >= 0).all() and (np.asarray(cell) < self.shape).all())

    def clear(self, point, extra=0.):
        """Exact circle versus closed blocked grid rectangles, including map edges."""
        p = np.asarray(point, float)[:2]
        r = self.radius + extra
        end = self.origin + np.asarray(self.shape) * self.resolution
        if not np.isfinite(p).all() or (p-r <= self.origin).any() or (p+r >= end).any():
            return False
        lo = np.maximum(0, self.cell(p-r)); hi = np.minimum(np.asarray(self.shape)-1, self.cell(p+r))
        ids = np.argwhere(self.blocked[lo[0]:hi[0]+1, lo[1]:hi[1]+1]) + lo
        if not len(ids):
            return True
        lower = self.origin + ids * self.resolution
        delta = np.maximum(np.maximum(lower-p, p-(lower+self.resolution)), 0.)
        return bool((np.sum(delta*delta, axis=1) > r*r + 1e-12).all())

    def segment(self, a, b):
        """Exact continuous capsule against closed cell rectangles.

        Endpoint circles and a straight centre segment define the capsule.
        No sample-spacing inflation is needed at a stopped start or goal.
        """
        a, b = np.asarray(a,float)[:2], np.asarray(b,float)[:2]
        delta=b-a;length2=float(delta@delta);r=self.radius
        if length2 < 1e-20:
            return self.clear(a)
        end=self.origin+np.asarray(self.shape)*self.resolution
        if (not np.isfinite([a,b]).all() or (np.minimum(a,b)-r<=self.origin).any()
                or (np.maximum(a,b)+r>=end).any()):return False
        lo=np.maximum(0,self.cell(np.minimum(a,b)-r))
        hi=np.minimum(np.asarray(self.shape)-1,self.cell(np.maximum(a,b)+r))
        ids=np.argwhere(self.blocked[lo[0]:hi[0]+1,lo[1]:hi[1]+1])+lo
        if not len(ids):return True
        lower=self.origin+ids*self.resolution;upper=lower+self.resolution
        enter=np.zeros(len(ids));leave=np.ones(len(ids))
        for axis in (0,1):
            if abs(delta[axis])<1e-15:
                outside=(a[axis]<lower[:,axis])|(a[axis]>upper[:,axis])
                enter[outside]=math.inf
            else:
                t0=(lower[:,axis]-a[axis])/delta[axis];t1=(upper[:,axis]-a[axis])/delta[axis]
                enter=np.maximum(enter,np.minimum(t0,t1));leave=np.minimum(leave,np.maximum(t0,t1))
        if (enter<=leave).any():return False
        endpoints=np.array([a,b])
        offset=np.maximum(np.maximum(lower[:,None,:]-endpoints,endpoints-upper[:,None,:]),0.)
        minimum=np.sum(offset*offset,axis=2).min(axis=1)
        corners=lower[:,None,:]+self.resolution*np.array([[0,0],[0,1],[1,0],[1,1]])
        t=np.clip(((corners-a)*delta).sum(axis=2)/length2,0.,1.)
        offset=corners-(a+t[:,:,None]*delta)
        minimum=np.minimum(minimum,np.sum(offset*offset,axis=2).min(axis=1))
        return bool((minimum>r*r+1e-12).all())

    def plan(self, start, goal, max_expansions=40000):
        start, goal = np.asarray(start)[:2], np.asarray(goal)[:2]
        if not self.clear(start) or not self.clear(goal):
            return None
        if self.segment(start, goal):
            return np.array([start, goal])
        s, t = tuple(self.cell(start)), tuple(self.cell(goal))
        if not self.inside(s) or not self.inside(t):
            return None
        # Arbitrary endpoints connect to neighbouring valid centres; never snap
        # through an uncertified connector or silently move the goal.
        def connectors(cell, point):
            result = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q = (cell[0]+dx, cell[1]+dy)
                    if self.inside(q) and self.allowed[q] and self.segment(point, self.centers[q]):
                        result.append(q)
            return result
        roots, ends = connectors(s, start), set(connectors(t, goal))
        if not roots or not ends:
            return None
        costs, parent, queue = {}, {}, []
        for q in roots:
            costs[q] = float(np.linalg.norm(self.centers[q]-start)); parent[q] = None
            heapq.heappush(queue, (costs[q]+float(np.linalg.norm(self.centers[q]-goal)), costs[q], q))
        closed = set(); found = None
        while queue and len(closed) < max_expansions:
            _, cost, q = heapq.heappop(queue)
            if q in closed or cost != costs.get(q):
                continue
            closed.add(q)
            if q in ends:
                found = q; break
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                n = (q[0]+dx, q[1]+dy)
                if not self.inside(n) or not self.allowed[n]:
                    continue
                if dx and dy and not (self.allowed[q[0]+dx,q[1]] and self.allowed[q[0],q[1]+dy]):
                    continue
                value = cost + self.resolution*math.hypot(dx,dy)
                if value >= costs.get(n, math.inf):
                    continue
                costs[n] = value; parent[n] = q
                heapq.heappush(queue, (value+float(np.linalg.norm(self.centers[n]-goal)), value, n))
        if found is None:
            return None
        cells = []
        while found is not None:
            cells.append(self.centers[found]); found = parent[found]
        points = np.array([start, *reversed(cells), goal])
        # Greedy shortcutting also certifies every surviving edge continuously.
        result = [points[0]]; index = 0
        while index < len(points)-1:
            next_index = len(points)-1
            while next_index > index and not self.segment(points[index], points[next_index]):
                next_index -= 1
            if next_index == index:
                return None
            result.append(points[next_index]); index = next_index
        return np.asarray(result)

    def observation_candidates(self, start, spacing_m=.35):
        cell = self.cell(start)
        if not self.inside(cell):
            return np.empty((0, 2))
        ids = np.argwhere(self.allowed)
        if not len(ids):
            return np.empty((0, 2))
        # Reachability is finally checked by plan(); component filtering is an
        # accelerator only, including the nearest valid start connector.
        near = ids[np.argmin(np.linalg.norm(self.centers[tuple(ids.T)]-np.asarray(start)[:2], axis=1))]
        component = self.components[tuple(near)]
        stride = max(1, int(round(spacing_m/self.resolution)))
        ids = ids[(self.components[tuple(ids.T)] == component) & (ids[:,0] % stride == 0) & (ids[:,1] % stride == 0)]
        points = self.centers[tuple(ids.T)]
        d = np.linalg.norm(points-np.asarray(start)[:2], axis=1)
        return points[(d >= .4) & (d <= 3.)]
