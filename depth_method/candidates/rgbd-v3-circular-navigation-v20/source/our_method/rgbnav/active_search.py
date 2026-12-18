"""Connected semantic/coverage exploration; detections are not a prerequisite."""
import math
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from .curvature_map import ArcChecker
from .planning_clearance import PlanningChecker


def connected_graph(grid, *, radius=None):
    known, occupied = grid.layers()
    if radius is None:
        radius = min(abs(grid.config['robot']['footprint_xy_m'][1]),
                     abs(grid.config['robot']['footprint_xy_m'][3]))*.7+grid.motion_margin
    free = known & ~occupied & (grid.obstacle_distance() >= radius)
    ids = np.arange(free.size).reshape(free.shape)
    rows, columns, weights = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        x0, x1 = max(0, -dx), free.shape[0]-max(0, dx)
        y0, y1 = max(0, -dy), free.shape[1]-max(0, dy)
        valid = free[x0:x1, y0:y1] & free[x0+dx:x1+dx, y0+dy:y1+dy]
        if dx and dy:
            valid &= free[x0+dx:x1+dx, y0:y1] & free[x0:x1, y0+dy:y1+dy]
        a = ids[x0:x1, y0:y1][valid]
        b = ids[x0+dx:x1+dx, y0+dy:y1+dy][valid]
        rows.extend((a, b)); columns.extend((b, a))
        weight = np.full(len(a), grid.resolution*math.hypot(dx, dy))
        weights.extend((weight, weight))
    graph = sparse.coo_matrix((np.concatenate(weights),
        (np.concatenate(rows), np.concatenate(columns))), shape=(free.size, free.size)).tocsr()
    return free, graph


def goal_distance_field(grid, goals):
    free, graph = connected_graph(grid, radius=grid.motion_margin+.10)
    cells = grid.cells(np.asarray(goals)[:, :2])
    cells = cells[grid.inside(cells)]
    if not len(cells):
        return None
    cells = cells[free[tuple(cells.T)]]
    if not len(cells):
        return None
    sources = np.unique(np.ravel_multi_index(cells.T, free.shape))
    return dijkstra(graph, directed=False, indices=sources, min_only=True).reshape(free.shape)


class ActiveSearch:
    def __init__(self, config):
        self.config = config
        self.params = config['active_exploration']
        self.last_info = {}
        self.guidance = np.empty((0, 2))
        self.failed = []

    def goals(self, grid, pose, time_s):
        free, graph = connected_graph(grid)
        start = grid.cells(pose[:2])
        self.guidance = np.empty((0, 2))
        if not grid.inside(start) or not free[tuple(start)]:
            self.last_info = dict(reason='start_needs_clearance_recovery', reachable_cells=0)
            return np.empty((0, 4))
        distances, parents = dijkstra(graph, directed=False,
            indices=int(np.ravel_multi_index(start, free.shape)), return_predecessors=True,
            limit=self.params['maximum_goal_distance_m']*2.)
        distance = distances.reshape(free.shape)
        known, occupied = grid.layers()
        reserve_turn=self.params.get('reserve_observation_turn',False)
        checker=PlanningChecker(grid) if reserve_turn else ArcChecker(grid)
        exact=None
        if reserve_turn and self.params.get('exact_observation_clearance'):
            from .rotation_clearance import RotationClearance
            exact=RotationClearance(grid,checker)
        if reserve_turn:
            a,b,c,d=grid.config['robot']['footprint_xy_m']
            radius=math.hypot(max(abs(a),abs(c))+checker.margin,
                              max(abs(b),abs(d))+checker.margin)
            # A fully known free circumscribed disk admits every heading,
            # including cell extent; transit corridors need no such disk.
            required=radius+grid.resolution/math.sqrt(2)
            turn_clearance=ndimage.distance_transform_edt(known&~occupied)*grid.resolution
        def observation_pocket(xy):
            # Candidate generation only needs the cheap known-space bound.
            # Revalidate complete rotations after ranking so low-score remote
            # frontiers do not repeatedly invoke the same C1 polygon replay.
            if exact is not None:return bool(exact.known[tuple(grid.cells(xy))])
            return not reserve_turn or turn_clearance[tuple(grid.cells(xy))]>=required
        gain = ndimage.uniform_filter((~known).astype(np.float32), size=21)
        semantic = grid.semantic_values()
        visit_size=(max(9,int(round(.65/grid.resolution))|1) if self.params.get('score_actual_waypoint') else 9)
        visits = ndimage.uniform_filter(grid.visits, size=visit_size)*visit_size**2
        coordinates = np.indices(free.shape).transpose(1, 2, 0)
        direct_distance = np.linalg.norm(grid.xy(coordinates)-pose[:2], axis=-1)
        cells = np.argwhere(np.isfinite(distance) &
            (direct_distance >= self.params['minimum_goal_distance_m']) &
            (direct_distance <= self.params['maximum_goal_distance_m']))
        # Sampling is spatial, independent of target class and scene layout.
        step = max(1, int(round(.20/grid.resolution)))
        cells = cells[(cells[:, 0] % step == 0) & (cells[:, 1] % step == 0)]
        options = []
        for cell in cells:
            xy = grid.xy(cell)
            if any(time_s-t < 15. and np.linalg.norm(xy-q) < .25 for t, q in self.failed):
                continue
            destination = int(np.ravel_multi_index(cell, free.shape))
            route = [destination]
            origin = int(np.ravel_multi_index(start, free.shape))
            while route[-1] != origin and parents[route[-1]] >= 0:
                route.append(int(parents[route[-1]]))
            if route[-1] != origin:
                continue
            path = grid.xy(np.column_stack(np.unravel_index(route[::-1], free.shape)))
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            k = max(1, min(len(path)-1, int(np.searchsorted(length, self.params['waypoint_horizon_m']))))
            while k > 1:
                waypoint = path[k]
                heading = math.atan2(*(waypoint-path[max(0, k-2)])[::-1])
                if observation_pocket(waypoint) and checker.pose(waypoint, heading)[0]:
                    break
                k -= 1
            waypoint = path[k]
            heading = math.atan2(*(waypoint-path[max(0, k-2)])[::-1])
            if length[k] < .20 or not observation_pocket(waypoint) or not checker.pose(waypoint, heading)[0]:
                continue
            if reserve_turn and np.linalg.norm(waypoint-pose[:2])<self.params.get('minimum_observation_travel_m',.20):
                continue
            if reserve_turn and any(time_s-t<15. and np.linalg.norm(waypoint-q)<.30 for t,q in self.failed):
                continue
            sem = float(semantic[tuple(cell)]) if grid.semantic_weight[tuple(cell)] > 0 else .15
            evaluated=grid.cells(waypoint) if self.params.get('score_actual_waypoint') else cell
            score = (self.params['semantic_weight']*sem+self.params['information_weight']*float(gain[tuple(evaluated)])
                     -self.params.get('distance_cost_weight', .20)*float(distance[tuple(cell)])
                     -self.params['visit_weight']*float(visits[tuple(evaluated)]))
            options.append((score, np.r_[waypoint, heading], path, sem))
        options.sort(key=lambda item: item[0], reverse=True)
        selected = []
        for option in options:
            if any(np.linalg.norm(option[1][:2]-other[1][:2]) < .18 for other in selected):
                continue
            if exact is not None and not exact.clear(option[1][:2]):continue
            selected.append(option)
            if len(selected) >= self.params['frontier_candidate_count']:
                break
        if selected:
            self.guidance = selected[0][2]
        self.last_info = dict(reason='semantic_connected_coverage_goals' if selected else 'no_connected_observation_goal',
            reachable_cells=int(np.isfinite(distance).sum()), candidates=len(selected),
            fallback_to_interior_coverage=True, rotation_required_at_transit_endpoint=reserve_turn,
            selected_semantic_value=selected[0][3] if selected else None)
        if exact is not None:self.last_info.update(full_turn_source='exact_cell_circle_and_original_C1_certificates',
            exact_C1_turn_rechecks=exact.rechecks,actual_waypoint_scored=bool(self.params.get('score_actual_waypoint')))
        return np.asarray([np.r_[q, max(0., selected[0][0]-score)]
                           for score, q, path, sem in selected], float).reshape(-1, 4)
