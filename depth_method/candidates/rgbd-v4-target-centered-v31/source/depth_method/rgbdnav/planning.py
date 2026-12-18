"""Forward SE(2) lattice search and frontier selection on measured evidence."""
import heapq
import itertools
import math
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def advance(pose, velocity, seconds):
    x, y, yaw = pose; v, w = velocity; turn = w * seconds
    length = v * seconds * np.sinc(turn / (2 * np.pi))
    return np.array([x + length * math.cos(yaw + turn / 2), y + length * math.sin(yaw + turn / 2), wrap(yaw + turn)])


def sweep(checker, pose, command, duration):
    grid = checker.grid
    count = max(2, int(math.ceil(abs(command[0]) * duration / (grid.resolution * .4))) + 1,
                int(math.ceil(abs(command[1]) * duration / .03)) + 1)
    return bool(checker.batch_poses([advance(pose, command, t) for t in np.linspace(0, duration, count)]).all())


class SE2Planner:
    def __init__(self, config):
        self.config = config; self.p = config['planner']; self.last_expansions = 0

    def route(self, checker, start, goal):
        """Return a checked first action; discretization is only for search keys."""
        speed = self.config['execution']['linear_speed_m_s']; rate = self.config['execution']['angular_speed_rad_s']
        primitives = [(speed, 0), (speed * .65, rate), (speed * .65, -rate), (0, rate), (0, -rate)]
        duration = self.p['primitive_s']; serial = itertools.count()
        def key(q): return (*np.rint(q[:2] / self.p['xy_key_m']).astype(int), int(round(wrap(q[2]) / self.p['yaw_key_rad'])))
        def heuristic(q): return np.linalg.norm(q[:2] - goal[:2]) / speed + abs(wrap(q[2] - goal[2])) / rate * .2
        queue = [(heuristic(start), next(serial), 0., np.asarray(start), None)]; costs = {key(start): 0.}
        self.last_expansions = 0
        while queue and self.last_expansions < self.p['max_expansions']:
            _, _, cost, pose, first = heapq.heappop(queue)
            if cost > costs.get(key(pose), math.inf) + 1e-8: continue
            self.last_expansions += 1
            if np.linalg.norm(pose[:2] - goal[:2]) <= self.p['goal_position_tolerance_m'] and abs(wrap(pose[2] - goal[2])) <= self.p['goal_yaw_tolerance_rad']:
                return np.zeros(2) if first is None else np.asarray(first)
            for command in primitives:
                following = advance(pose, command, duration); new_cost = cost + duration
                k = key(following)
                if new_cost >= costs.get(k, math.inf) - 1e-8: continue
                if not sweep(checker, pose, command, duration): continue
                costs[k] = new_cost
                heapq.heappush(queue, (new_cost + heuristic(following), next(serial), new_cost, following,
                                      command if first is None else first))
        return None

    def frontier(self, grid, pose):
        known, occupied = grid.layers()
        neighbour_unknown = np.zeros_like(known)
        unknown = ~known & ~occupied
        neighbour_unknown[1:] |= unknown[:-1]; neighbour_unknown[:-1] |= unknown[1:]
        neighbour_unknown[:, 1:] |= unknown[:, :-1]; neighbour_unknown[:, :-1] |= unknown[:, 1:]
        cells = np.column_stack(np.nonzero(known & ~occupied & neighbour_unknown))
        if not len(cells): return None
        xy = grid.xy(cells); delta = xy - pose[:2]; distance = np.linalg.norm(delta, axis=1)
        valid = (distance >= self.p['frontier_min_range_m']) & (distance <= self.p['frontier_max_range_m'])
        if not valid.any(): return None
        xy = xy[valid]; delta = delta[valid]
        # Geometric exploration baseline. No oracle semantic bearing is supplied.
        headings = np.arctan2(delta[:, 1], delta[:, 0])
        i = np.argmin(np.linalg.norm(delta, axis=1) + .3 * np.abs(np.arctan2(np.sin(headings-pose[2]), np.cos(headings-pose[2]))))
        return np.array([*xy[i], headings[i]])
