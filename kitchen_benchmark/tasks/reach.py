"""Candidate locked-base screening against CAD envelope and nominal SDK TCP length."""

from functools import lru_cache
import math

CAD_X = (-0.29850, 0.27750)
CAD_Y = (-0.22814, 0.22786)
KEEP_OUT = {
    "TableA": (0.52, 2.32, 0.4005, 1.0995),
    "TableB": (0.5205, 1.2195, 1.10, 2.90),
    "SinkFrame": (0.545, 1.195, 3.10, 4.00),
    "door_sweep": (1.37, 1.86, 1.025, 1.55),
}
SHOULDER_Z = 0.95038759
TCP_RADIUS = 0.805


def blocked(x, y, heading):
    a = math.radians(heading)
    ux = (math.cos(a), math.sin(a))
    uy = (-ux[1], ux[0])
    hx, hy = (CAD_X[1] - CAD_X[0]) / 2, (CAD_Y[1] - CAD_Y[0]) / 2
    cx = x + sum(CAD_X) * 0.5 * ux[0] + sum(CAD_Y) * 0.5 * uy[0]
    cy = y + sum(CAD_X) * 0.5 * ux[1] + sum(CAD_Y) * 0.5 * uy[1]
    hits = []
    for name, (x0, x1, y0, y1) in KEEP_OUT.items():
        dx, dy = cx - (x1 + x0) * 0.5, cy - (y1 + y0) * 0.5
        for ax, ay in ((1, 0), (0, 1), ux, uy):
            r = hx * abs(ax * ux[0] + ay * ux[1]) + hy * abs(ax * uy[0] + ay * uy[1])
            r += (x1 - x0) * 0.5 * abs(ax) + (y1 - y0) * 0.5 * abs(ay)
            if abs(dx * ax + dy * ay) > r:
                break
        else:
            hits.append(name)
    return hits


def center_distance(x, y, heading, xyz):
    a = math.radians(heading)
    return min(
        math.dist((x - math.sin(a) * d, y + math.cos(a) * d, SHOULDER_Z), xyz) for d in (-0.031, 0.031)
    )


@lru_cache(maxsize=1)
def fridge_candidates():
    evaluated = clear = 0
    best = None
    for xi in range(26):
        x = 1.10 + 0.05 * xi
        for yi in range(5):
            gap = 0.05 + 0.05 * yi
            for yaw in (-20, -10, 0, 10, 20):
                heading = -90 + yaw
                a = math.radians(heading)
                front = -min(dx * math.sin(a) + dy * math.cos(a) for dx in CAD_X for dy in CAD_Y)
                y = 1.0995 + gap + front
                evaluated += 1
                if any(
                    blocked(x + off, y, heading + turn)
                    for off in (-0.05, 0, 0.05)
                    for turn in (-12, 0, 12)
                ):
                    continue
                clear += 1
                worst = max(center_distance(x, y, heading, (b, 0.65, 1.204)) for b in (1.50, 1.72))
                rank = (worst, abs(yaw), x, y, heading)
                best = rank if best is None or rank < best else best
    if best is None:
        raise ValueError("No collision-clear candidate refrigerator dock")
    return dict(
        evaluated=evaluated,
        clear_for_extreme_perturbations=clear,
        selected_pose=[round(v, 6) for v in best[2:]],
        best_nominal_worst_bottle_center_distance_m=round(best[0], 5),
    )
