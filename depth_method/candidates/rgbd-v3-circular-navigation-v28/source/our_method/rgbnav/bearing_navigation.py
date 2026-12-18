"""Known-free observation pockets guided by an RGB ray, without object range."""
import math

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

from .active_search import connected_graph
from .planning_clearance import PlanningChecker


def bearing_observation_goals(grid, pose, origin, direction, *, failed=(), time_s=0.):
    direction = np.asarray(direction, float)
    if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
        return np.empty((0, 4))
    direction = direction / np.linalg.norm(direction)
    free, graph = connected_graph(grid)
    start = grid.cells(pose[:2])
    if not grid.inside(start) or not free[tuple(start)]:
        return np.empty((0, 4))
    distances = dijkstra(graph, directed=False, indices=int(np.ravel_multi_index(start, free.shape)), limit=4.)
    distances = distances.reshape(free.shape)
    known, occupied = grid.layers()
    a, b, c, d = grid.config['robot']['footprint_xy_m']
    checker = PlanningChecker(grid)
    radius = math.hypot(max(abs(a), abs(c)) + checker.margin,
                        max(abs(b), abs(d)) + checker.margin) + grid.resolution / math.sqrt(2)
    clearance = ndimage.distance_transform_edt(known & ~occupied) * grid.resolution
    rotations=None
    if grid.config['active_exploration'].get('exact_observation_clearance'):
        from .rotation_clearance import RotationClearance
        rotations=RotationClearance(grid,checker)
    cells = np.argwhere(np.isfinite(distances) & (rotations.known if rotations is not None else clearance >= radius))
    step = max(1, int(round(.10 / grid.resolution)))
    cells = cells[(cells[:, 0] % step == 0) & (cells[:, 1] % step == 0)]
    if not len(cells):
        return np.empty((0, 4))
    points = grid.xy(cells)
    delta = points - np.asarray(pose[:2])
    travel = np.linalg.norm(delta, axis=1)
    forward = delta @ direction
    side = delta @ np.array([-direction[1], direction[0]])
    valid = ((travel >= .55) & (travel <= 1.75) & (forward >= -.20)
             & ((forward >= .15) | (abs(side) >= .45)))
    points, cells, forward, side = points[valid], cells[valid], forward[valid], side[valid]
    if not len(points):
        return np.empty((0, 4))
    cost = (.25 * distances[tuple(cells.T)] - .9 * np.clip(forward, 0., 1.2)
            - .35 * np.clip(abs(side), 0., .75) + .08 * np.minimum(grid.visits[tuple(cells.T)], 10.))
    # This point merely gives a direction for the attached camera at the next
    # viewpoint. Its4m range is never a measured target position or dock goal.
    look_direction_point = np.asarray(origin, float) + 4. * direction
    headings = np.arctan2(look_direction_point[1] - points[:, 1], look_direction_point[0] - points[:, 0])
    selected = []
    for index in np.argsort(cost):
        xy = points[index]
        if any(0. <= time_s - stamp < 20. and np.linalg.norm(xy - old) < .35 for stamp, old in failed):
            continue
        if any(np.linalg.norm(xy - item[:2]) < .30 for item in selected):
            continue
        if rotations is not None and not rotations.clear(xy):continue
        q = np.r_[xy, headings[index]]
        if checker.batch_poses([q], require_known=True).all():
            selected.append(np.r_[q, cost[index]])
        if len(selected) >= 12:
            break
    if not selected:
        return np.empty((0, 4))
    goals = np.asarray(selected)
    goals[:, 3] -= goals[:, 3].min()
    return goals
