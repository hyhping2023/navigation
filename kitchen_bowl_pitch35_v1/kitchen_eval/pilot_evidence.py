"""Private, current-layout observer for the stationary pilot. Units are metres and seconds."""
import math

TOMATOES = ("TomatoLeft", "TomatoRight")
TASKS = ("B1", "C1", "E1", "D1")
WINDOW = 0.20


def part(path):
    if "/Items/Fridge/Case/ShelfCollision" in path:
        return "Shelf"
    if "/Tables/" in path and "RoundedWhiteTop" in path:
        return path.split("/Tables/")[1].split("/")[0]
    if "/Items/" in path:
        return path.split("/Items/")[1].split("/")[0]
    if "/RobotDock/L1/" in path:
        return "Robot"
    return path


class Observer:
    def __init__(self, task):
        if task not in TASKS:
            raise ValueError(task)
        self.task = task
        self.previous = {}
        self.crossed = set()
        self.stable_since = {}
        self.door_closed_after = False
        self.last_angle = 0.

    def stable(self, key, test, t):
        if not test:
            self.stable_since.pop(key, None)
            return False
        return t - self.stable_since.setdefault(key, t) >= WINDOW - 1e-8

    def sample(self, t, units, support, touched_by_robot, angle, thermal=None):
        # Positions are rigid body bottom origins in the fixed kitchen frame.
        # Velocities are world magnitudes. All support pairs have upward load.
        def resting(child, parent):
            return ((child, parent) in support and child not in touched_by_robot
                    and units[child][3] < .025 and units[child][4] < .35)

        def nested(child, parent, radius, zlo, zhi):
            a, b = units[child], units[parent]
            return (resting(child, parent) and math.dist(a[:2], b[:2]) < radius
                    and zlo <= a[2] - b[2] <= zhi)

        new = set()
        for n in TOMATOES:
            xyz = units[n][:3]
            prev = self.previous.get(n)
            # Interpolate through the front plane of the case; do not count
            # software placement on the table or an exit through a wall.
            if prev and prev[1] <= 1.085 < xyz[1] and angle > 5:
                f = (1.085 - prev[1]) / (xyz[1] - prev[1])
                x, z = (prev[i] + f * (xyz[i]-prev[i]) for i in (0, 2))
                if abs(x-1.96) < .15 and .79 < z < 1.15:
                    new.add(n)
            self.previous[n] = list(xyz)
        self.crossed.update(new)
        if self.crossed and self.last_angle > 3 >= angle:
            self.door_closed_after = True
        if angle > 3:
            self.door_closed_after = False
        self.last_angle = angle
        shelf = {n for n in TOMATOES if self.stable(n+"_shelf", resting(n, "Shelf"), t)}
        stock = any(n not in shelf and (set(TOMATOES)-{n}) <= shelf for n in self.crossed)
        closed = self.stable("closed", self.door_closed_after and abs(angle) <= 3, t)
        bowl = self.stable("small_table", resting("BowlSmall", "TableA"), t)
        if self.task == "B1":
            large = self.stable("large_basin", nested("BowlLarge","WashBasin",.05,-.005,.065),t)
            return dict(small_a=bowl, large_basin=large)
        if self.task == "C1":
            on_table = [self.stable(n+"_table",resting(n,"TableA"),t) for n in TOMATOES]
            serve = any(ok and n in self.crossed for n,ok in zip(TOMATOES,on_table))
            remaining = (bool(shelf) if not self.crossed else stock)
            return dict(take=bool(new),serve=serve,other_shelf=remaining,close=closed)
        if self.task == "E1":
            inside = [self.stable(n+"_small",nested(n,"BowlSmall",.05,-.005,.068),t) for n in TOMATOES]
            serve = any(ok and n in self.crossed for n,ok in zip(TOMATOES,inside))
            return dict(bowl=bowl,take=bool(new),serve=serve,close=closed and stock)
        if thermal is None:
            return dict(heat=None,soft_pot=None,off=None,stock=stock and closed)
        return dict(heat=thermal["heat"],soft_pot=thermal["soft_pot"],off=thermal["off"],stock=stock and closed)
