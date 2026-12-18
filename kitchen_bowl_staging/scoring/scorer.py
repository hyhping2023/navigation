"""Offline, evaluator-private scoring for the L1 Air kitchen benchmark."""

import math
from numbers import Real

HZ = 60
HANDS = ("left", "right")
CORE = ("P1", "U1", "U2", "P2", "U3", "U4", "U5", "T1", "T2", "T3", "T4", "F", "T5", "C", "L1", "L2", "L3")
CONDITIONAL = ("S1", "S2")
TASKS = CORE + CONDITIONAL
LIMIT = {
    task: 60 if i < 7 else 180 if task in ("L1", "L2", "L3", "S2") else 90 for i, task in enumerate(TASKS)
}
COS15 = math.cos(math.radians(15))
EPS = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    require(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x), "expected finite number")
    return x


def vector(x, n):
    require(isinstance(x, (list, tuple)) and len(x) == n, f"expected {n}-vector")
    for v in x:
        number(v)
    return x


def points(x):
    require(isinstance(x, list) and len(x) >= 3, "incomplete envelope")
    for p in x:
        vector(p, 3)


def names(x):
    require(isinstance(x, list) and all(isinstance(v, str) and v for v in x), "expected list of IDs")
    return x


def unit(v, n):
    vector(v, n)
    require(abs(math.hypot(*v) - 1) < 0.001, "expected unit axis")
    return v


def validate(task, c, fs):
    require(task in TASKS, "unknown task")
    require(isinstance(fs, list) and fs, "empty trace")
    ids = names(c["inventory"])
    require(ids and len(ids) == len(set(ids)), "invalid inventory")
    for i, f in enumerate(fs):
        require(type(f["tick"]) is int and f["tick"] == i, "trace must start at tick zero and be contiguous")
        names(f["violations"])
        require(set(f["objects"]) == set(ids), "missing or unexpected object")
        for b in f["objects"].values():
            vector(b["position"], 3)
            unit(b["axis"], 3)
            points(b["vertices"])
            points(b["base"])
            require(set(names(b["base_supports"])) <= set(names(b["supports"])), "unknown base support")
            for val in (b["speed"], b["angular_speed"], *(b["relative_speed"][h] for h in HANDS)):
                require(number(val) >= 0, "negative speed")
        for h in HANDS:
            points(f["hands"][h]["vertices"])
        require(isinstance(f["contacts"], list), "missing contact stream")
        for p in f["contacts"]:
            names([p["a"], p["b"]])
            vector(p["point"], 3)
        if task in ("U3", "F", "T5", "L1", "L2"):
            number(f["door"]["angle"])
            number(f["door"]["speed"])
        if task in ("C", "L3"):
            vector(f["objects"]["knife"]["blade_ref"], 3)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def obj(f, k):
    return f["objects"][k]


def matches(shape, name):
    return shape == name or shape.startswith(name + ".")


def contacts(f, a, b):
    return [
        p["point"]
        for p in f["contacts"]
        if (matches(p["a"], a) and matches(p["b"], b)) or (matches(p["a"], b) and matches(p["b"], a))
    ]


def touch(f, k):
    return any(contacts(f, h, k) for h in HANDS)


def pads(f, h, k):
    return all(contacts(f, h + ".pad" + n, k) for n in ("1", "2"))


def held(f, h, k, shape=None):
    b = obj(f, k)
    return pads(f, h, shape or k) and not b["supports"] and b["relative_speed"][h] < 0.02


def other(h):
    require(h in HANDS, "unknown hand")
    return HANDS[1 - HANDS.index(h)]


def stable(f, k):
    b = obj(f, k)
    return not touch(f, k) and b["speed"] < 0.02 and b["angular_speed"] < math.radians(5)


def on(f, k, s, base=False):
    b = obj(f, k)
    return set(b["supports"]) == {s} and (not base or s in b["base_supports"])


def upright(f, k):
    return obj(f, k)["axis"][2] >= COS15 - EPS


def region(c, k):
    r = c["regions"][k]
    if isinstance(r, dict):
        center = vector(r["center"], 2)
        extent = vector(r["half"], 2)
        yaw = number(r["yaw"])
        z = vector(r["z"], 2)
        require(min(extent) > 0 and z[0] < z[1], "invalid region")
        return center, extent, yaw, z
    lo, hi = r
    vector(lo, 3)
    vector(hi, 3)
    require(all(l < h for l, h in zip(lo, hi)), "invalid volume")
    return (
        [(a + b) / 2 for a, b in zip(lo[:2], hi[:2])],
        [(b - a) / 2 for a, b in zip(lo[:2], hi[:2])],
        0,
        [lo[2], hi[2]],
    )


def local(p, center, yaw):
    dx, dy = p[0] - center[0], p[1] - center[1]
    return (dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw))


def contained(c, f, k, r, part="vertices", volume=False):
    mid, extent, yaw, z = region(c, r)
    return all(
        (not volume or z[0] - EPS <= p[2] <= z[1] + EPS)
        and all(abs(v) <= e + EPS for v, e in zip(local(p, mid, yaw), extent))
        for p in obj(f, k)[part]
    )


def polygon(points2):
    pts = sorted(set((p[0], p[1]) for p in points2))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                a, b = out[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                out.pop()
            out.append(p)
        return out

    return half(pts)[:-1] + half(reversed(pts))[:-1] if len(pts) > 1 else pts


def edges(poly):
    return zip(poly, poly[1:] + poly[:1])


def intersect(a, b):
    for shape in (a, b):
        for p, q in edges(shape):
            n = (q[1] - p[1], p[0] - q[0])
            a0, a1 = min(dot(v, n) for v in a), max(dot(v, n) for v in a)
            b0, b1 = min(dot(v, n) for v in b), max(dot(v, n) for v in b)
            if a1 < b0 - EPS or b1 < a0 - EPS:
                return False
    return True


def intersects_region(c, verts, r):
    center, half, yaw, z = region(c, r)
    if min(v[2] for v in verts) > z[1] + EPS or max(v[2] for v in verts) < z[0] - EPS:
        return False
    a = polygon([local(p, center, yaw) for p in verts])
    b = polygon([(x, y) for x in (-half[0], half[0]) for y in (-half[1], half[1])])
    return intersect(a, b)


def dist_seg(p, a, b):
    p = p[:2]
    d = [b[0] - a[0], b[1] - a[1]]
    dd = dot(d, d)
    require(dd > 0, "zero-length segment")
    t = max(0, min(1, dot([p[0] - a[0], p[1] - a[1]], d) / dd))
    return math.dist(p, [a[0] + t * d[0], a[1] + t * d[1]])


def edge_gap(f, k, l):
    a, b = (polygon(obj(f, key)["vertices"]) for key in (k, l))
    if intersect(a, b):
        return 0
    return min(dist_seg(p, v, w) for pts, shape in ((a, b), (b, a)) for p in pts for v, w in edges(shape))


def aligned(c, f, k):
    a, b = c["line"]
    axis = obj(f, k)["axis"]
    direction = [b[0] - a[0], b[1] - a[1]]
    return (
        dist_seg(obj(f, k)["position"], a, b) <= 0.02 + EPS
        and abs(dot(axis[:2], direction)) >= math.cos(math.radians(12)) * math.hypot(*direction) - EPS
    )


def run_end(fs, pred, seconds=1.0, end=None):
    end = len(fs) - 1 if end is None else end
    start = end - math.ceil(seconds * HZ)
    return start >= 0 and all(pred(fs[i]) for i in range(start, end + 1))


class Results:
    def __init__(self, fs):
        self.frames = fs
        self.stages = {}
        self.fatal = None

    def event(self, name, index, **roles):
        self.stages[name] = None if index is None else dict(tick=index, time_s=index / HZ, **roles)

    def final(self, name, pred, **roles):
        self.event(name, len(self.frames) - 1 if run_end(self.frames, pred) else None, **roles)

    def invariant(self, name, pred):
        bad = next((i for i, f in enumerate(self.frames) if not pred(f)), None)
        self.event(name, len(self.frames) - 1 if bad is None else None)
        if bad is not None and self.fatal is None:
            self.fatal = (bad, name)


def bottle_in(c, f, k, r):
    return upright(f, k) and on(f, k, "table", True) and contained(c, f, k, r, "base") and stable(f, k)


def find(fs, pred, start=0):
    return next((i for i in range(start, len(fs)) if pred(fs[i])), None)


def pick(t, c, fs, out):
    k = "bottle"
    initial = min(v[2] for v in obj(fs[0], k)["base"])
    require(on(fs[0], k, "table", True) and not contained(c, fs[0], k, "blue", "base"), "invalid pick reset")
    receiver = c["hand"]
    donor = other(receiver) if t == "P2" else receiver

    def lift(f):
        return (
            held(f, donor, k)
            and not contacts(f, other(donor), k)
            and min(v[2] for v in obj(f, k)["base"]) >= initial + 0.03 - EPS
        )

    first = find(fs, lift)
    out.event("lift", first, hand=donor, object=k)
    if t == "P1":
        out.invariant("other_hand_clear", lambda f: not contacts(f, other(receiver), k))
    else:
        phase = 0
        both = received = None
        start = None
        for i, f in enumerate(fs):
            if phase == 3:
                break
            if obj(f, k)["supports"] or not touch(f, k):
                phase = 0
                start = None
            elif phase == 0 and lift(f):
                phase = 1
            elif phase == 1 and contacts(f, donor, k) and contacts(f, receiver, k):
                both = i
                phase = 2
            elif phase == 2:
                if held(f, receiver, k) and not contacts(f, donor, k):
                    start = i if start is None else start
                    if i - start >= 15:
                        received = i
                        phase = 3
                else:
                    start = None
        out.event("bilateral_contact", both, object=k)
        out.event("receiver_hold", received, hand=receiver, object=k)
    final_start = len(fs) - 1 - HZ
    # The named placing hand must be the last hand to manipulate the object.
    last = next((i for i in range(len(fs) - 1, -1, -1) if touch(fs[i], k)), None)
    placed = last is not None and last < final_start and bool(contacts(fs[last], receiver, k))
    out.final("released_in_blue", lambda f: placed and bottle_in(c, f, k, "blue"), object=k)


def score(task, config, frames):
    try:
        validate(task, config, frames)
        violations = next(((i, f["violations"][0]) for i, f in enumerate(frames) if f["violations"]), None)
        timeout = (LIMIT[task] * HZ + 1, "timeout") if len(frames) - 1 > LIMIT[task] * HZ else None
        cut = min((item for item in (violations, timeout) if item), default=None)
        evaluated = frames[: cut[0] + 1] if cut else frames
        out = Results(evaluated)
        TASK_FUNCTIONS[task](task, config, evaluated, out)
        fatal = min((item for item in (cut, out.fatal) if item), default=None)
        first = next((key for key, val in out.stages.items() if val is None), None)
        return dict(
            task=task,
            valid=True,
            success=fatal is None and first is None,
            stages=out.stages,
            first_failure=(fatal[1] if fatal else first),
            failure_tick=fatal[0] if fatal else None,
        )
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as e:
        return dict(
            task=task,
            valid=False,
            success=False,
            stages={},
            first_failure="invalid_evidence",
            detail=str(e),
            failure_tick=None,
        )


TASK_FUNCTIONS = {"P1": pick, "P2": pick}


def ring_distance(c, f):
    return math.dist(obj(f, "plate")["position"][:2], vector(c["ring"], 2))


def touched_moving(fs, k):
    for i in range(1, len(fs)):
        prev, now = fs[i - 1], fs[i]
        if math.dist(obj(prev, k)["position"], obj(now, k)["position"]) > 1e-7 and (
            touch(prev, k) or touch(now, k)
        ):
            return i
    return None


def placed(c, f, k, where, support="table"):
    return contained(c, f, k, where) and on(f, k, support) and stable(f, k)


def tool_home(c, f):
    axis = unit(c["tool_axis"], 2)
    return (
        placed(c, f, "knife", "tool", c.get("tool_support", "table"))
        and dot(obj(f, "knife")["axis"], axis) >= COS15 - EPS
    )


def relative_placement(f, source, target, direction, low, high):
    unit(direction, 2)
    a, b = obj(f, source), obj(f, target)
    gap = min(dot(v, direction) for v in b["vertices"]) - max(dot(v, direction) for v in a["vertices"])
    cross = [-direction[1], direction[0]]
    side = abs(dot(b["position"], cross) - dot(a["position"], cross))
    return low - EPS <= gap <= high + EPS and side <= 0.04 + EPS


def surfaces(t, c, fs, out):
    start = fs[0]
    if t == "U1":
        require(
            obj(start, "bottle")["axis"][2] <= math.cos(math.radians(75)) + EPS
            and abs(obj(start, "bottle")["axis"][2]) <= math.cos(math.radians(75)) + EPS,
            "bottle not lying down",
        )
        origin = obj(start, "bottle")["position"][:2]

        def righted(f):
            b = obj(f, "bottle")
            center = [sum(v[i] for v in b["base"]) / len(b["base"]) for i in (0, 1)]
            return (
                stable(f, "bottle")
                and upright(f, "bottle")
                and on(f, "bottle", "table", True)
                and all(
                    not (matches(pair["a"], "bottle") or matches(pair["b"], "bottle"))
                    or "table" in (pair["a"], pair["b"])
                    for pair in f["contacts"]
                )
                and math.dist(center, origin) <= 0.15 + EPS
            )

        out.event("bottle_contact", find(fs, lambda f: touch(f, "bottle")), object="bottle")
        out.final("upright_at_original_site", righted)
    if t in ("U2", "T4", "S2"):
        minimum = 0.15 if t != "S2" else 0.02
        require(ring_distance(c, start) >= minimum - EPS, "plate starts at destination")
        if t == "T4":
            out.invariant("cup_carried_on_plate", lambda f: on(f, "cup", "plate", True) and upright(f, "cup"))
        else:
            out.invariant("plate_supported_continuously", lambda f: on(f, "plate", "table"))
        out.event("plate_moved_by_hand", touched_moving(fs, "plate"), object="plate")
        out.final(
            "plate_in_ring",
            lambda f: ring_distance(c, f) <= 0.02 + EPS
            and stable(f, "plate")
            and on(f, "plate", "table")
            and (t != "T4" or stable(f, "cup")),
        )
    if t == "U4":
        a, b = c["line"]
        d = (b[0] - a[0], b[1] - a[1])
        require(
            abs(dot(obj(start, "cucumber")["axis"], d)) <= math.cos(math.radians(35)) * math.hypot(*d) + EPS,
            "cucumber already oriented",
        )
        out.final(
            "aligned_on_board",
            lambda f: aligned(c, f, "cucumber") and on(f, "cucumber", "board") and stable(f, "cucumber"),
        )
    if t == "U5":
        require(not tool_home(c, start), "tool starts in goal")
        out.event(
            "gripped_handle",
            find(
                fs,
                lambda f: any(
                    pads(f, h, "knife.handle") and obj(f, "knife")["relative_speed"][h] < 0.02 for h in HANDS
                ),
            ),
        )
        out.invariant("fingers_clear_of_blade", lambda f: not touch(f, "knife.blade"))
        out.final("tool_returned", lambda f: tool_home(c, f))
    if t == "T1":
        right, back = unit(c["diner_right"], 2), unit(c["diner_back"], 2)
        require(abs(dot(right, back)) < 0.001, "invalid diner frame")

        def right_of_plate(f):
            return relative_placement(f, "plate", "cup", right, 0.02, 0.08)

        def behind_cup(f):
            return relative_placement(f, "cup", "bottle", back, 0.02, 0.10)

        require(not (right_of_plate(start) and behind_cup(start)), "arrangement already satisfied")
        out.final(
            "cup_right_of_plate",
            lambda f: right_of_plate(f)
            and stable(f, "cup")
            and upright(f, "cup")
            and on(f, "cup", "table", True),
        )
        out.final(
            "bottle_behind_cup",
            lambda f: behind_cup(f)
            and stable(f, "bottle")
            and upright(f, "bottle")
            and on(f, "bottle", "table", True),
        )
        out.invariant(
            "plate_stayed_put",
            lambda f: math.dist(obj(f, "plate")["position"], obj(start, "plate")["position"]) <= 0.02 + EPS,
        )
    if t == "T2":
        require(
            all(intersects_region(c, obj(start, k)["vertices"], "work") for k in ("carrot", "tomato")),
            "work area not occupied",
        )
        out.invariant(
            "cucumber_stayed_put",
            lambda f: math.dist(obj(f, "cucumber")["position"], obj(start, "cucumber")["position"])
            <= 0.02 + EPS,
        )
        for k in ("carrot", "tomato"):
            out.final(k + "_parked", lambda f: placed(c, f, k, "parking"), object=k)
        out.final(
            "board_clear",
            lambda f: not any(intersects_region(c, b["vertices"], "work") for b in f["objects"].values()),
        )
    if t == "T3":
        assignments = {"cucumber": "green", "carrot": "green", "tomato": "yellow"}
        require(not all(placed(c, start, k, r) for k, r in assignments.items()), "sorting already satisfied")
        for k, r in assignments.items():
            out.final(k + "_sorted", lambda f: placed(c, f, k, r), object=k)
    if t in ("S1", "S2"):
        for k in (("cup",) if t == "S1" else ("cup", "cup2")):

            def inside(f):
                return (
                    contained(c, f, k, "sink", volume=True)
                    and max(p[2] for p in obj(f, k)["vertices"]) < region(c, "sink")[3][1]
                    and on(f, k, "basin")
                    and stable(f, k)
                )

            require(not inside(start), "cup starts in basin")
            out.final(k + "_in_basin", inside, object=k)
        if t == "S2":
            out.final(
                "dining_area_clear",
                lambda f: not any(
                    intersects_region(c, b["vertices"], "dining") for b in f["objects"].values()
                ),
            )


TASK_FUNCTIONS.update(dict.fromkeys(("U1", "U2", "T4", "U4", "U5", "T1", "T2", "T3", "S1", "S2"), surfaces))


def outside(c, vertices):
    return min(p[1] for p in vertices) >= number(c["front_y"]) - EPS


def clear_opening(c, f):
    # Cabinet interior extends up to the calibrated front plane. Contents fully behind
    # it are safe; an envelope straddling the doorway obstructs closure.
    front = number(c["front_y"])
    for hand in f["hands"].values():
        if intersects_region(c, hand["vertices"], "shelf") and not outside(c, hand["vertices"]):
            return False
    for b in f["objects"].values():
        v = b["vertices"]
        if min(p[1] for p in v) < front < max(p[1] for p in v) and intersects_region(c, v, "shelf"):
            return False
    return True


def opening(fs, h, angle):
    engaged = False
    for i, f in enumerate(fs):
        if not pads(f, h, "door.handle"):
            engaged = False
        elif f["door"]["angle"] <= math.radians(5):
            engaged = True
        elif engaged and f["door"]["angle"] >= angle:
            return i
    return None


def closed(c, f):
    return (
        abs(f["door"]["angle"]) <= math.radians(5)
        and abs(f["door"]["speed"]) < math.radians(5)
        and not touch(f, "door")
        and clear_opening(c, f)
    )


def close_after(c, fs, start):
    if start is None:
        return None
    for i in range(max(1, start + 1), len(fs)):
        prev, f = fs[i - 1], fs[i]
        if prev["door"]["angle"] <= math.radians(5) or f["door"]["angle"] > math.radians(5):
            continue
        j = i - 1
        while j > 0 and fs[j]["door"]["angle"] < fs[j - 1]["door"]["angle"] - EPS:
            j -= 1
        if (
            j >= start
            and all(clear_opening(c, fs[v]) for v in range(j, i + 1))
            and any(all(contacts(fs[v], h, "door") for v in range(j, i + 1)) for h in HANDS)
        ):
            return i
    return None


def take_out(c, fs, k, hold, openings):
    angle = c["door_clear_angle"]
    first_grasp = None
    for hand in HANDS:
        holder = other(hand)
        began = openings.get(holder)
        if hold and began is None:
            continue
        carrying = None
        segment_ok = False
        connected = False
        for i, f in enumerate(fs):
            if not pads(f, holder, "door.handle"):
                connected = False
            elif f["door"]["angle"] <= math.radians(5):
                connected = True
            if hold and (i < began or not connected or f["door"]["angle"] < angle):
                carrying = None
                segment_ok = False
                continue
            hand_out = outside(c, f["hands"][hand]["vertices"])
            if hand_out and carrying is None:
                segment_ok = True
            if not segment_ok or not held(f, hand, k):
                carrying = None
                continue
            if not hand_out and not outside(c, obj(f, k)["vertices"]):
                carrying = i if carrying is None else carrying
                if first_grasp is None or carrying < first_grasp[0]:
                    first_grasp = (carrying, hand)
            if carrying is not None and hand_out and outside(c, obj(f, k)["vertices"]):
                return carrying, i, hand
    if first_grasp is not None:
        return first_grasp[0], None, first_grasp[1]
    return None, None, None


def inserted(c, fs, k, start, hold):
    for hand in HANDS:
        holder = other(hand)
        entered = deposited = None
        approached = False
        for i in range(start, len(fs)):
            f = fs[i]
            if hold and (not pads(f, holder, "door.handle") or f["door"]["angle"] < c["door_clear_angle"]):
                approached = False
                entered = deposited = None
                continue
            hand_out = outside(c, f["hands"][hand]["vertices"])
            if hand_out and held(f, hand, k):
                approached = True
            if entered is None and approached and not hand_out and held(f, hand, k):
                entered = i
            if entered is not None and on(f, k, "shelf", True) and contained(c, f, k, "shelf", volume=True):
                deposited = i
            if deposited is not None and hand_out and not contacts(f, hand, k):
                return i, hand
            if entered is not None and hand_out and deposited is None:
                approached = False
                entered = None
    return None, None


def fridges(t, c, fs, out):
    start = fs[0]
    if t == "U3" and c["mode"] == "close":
        require(start["door"]["angle"] > math.radians(5), "door starts closed")
        out.event("pushed_closed", close_after(c, fs, 0))
        out.final("closed_after_release", lambda f: closed(c, f))
        return
    angle = number(c["door_clear_angle"])
    require(math.radians(5) < angle < math.pi, "invalid calibrated open angle")
    op = {h: opening(fs, h, angle) for h in HANDS}
    if t in ("U3", "F", "L1"):
        require(start["door"]["angle"] <= math.radians(5), "door starts open")
        choices = [(tick, h) for h, tick in op.items() if tick is not None]
        tick, h = min(choices) if choices else (None, None)
        out.event("opened_by_handle", tick, hand=h)
        if t == "U3":
            require(c["mode"] == "open", "unknown door mode")
            ok = any(
                when is not None
                and len(fs) - 1 - HZ >= when
                and run_end(
                    fs,
                    lambda f: pads(f, hand, "door.handle")
                    and f["door"]["angle"] >= angle
                    and abs(f["door"]["speed"]) < math.radians(5),
                )
                for hand, when in op.items()
            )
            out.event("held_open", len(fs) - 1 if ok else None)
            return
    drinks = ["drink_a", "drink_b"]
    if t in ("F", "L1"):
        require(
            all(on(start, k, "shelf", True) and contained(c, start, k, "shelf", volume=True) for k in drinks),
            "selection bottles must start on the shelf",
        )
        side = c["side"]
        require(side in HANDS, "invalid frontal side")
        right = unit(c["front_right"], 2)
        order = sorted(drinks, key=lambda k: dot(obj(start, k)["position"], right))
        require(
            dot(obj(start, order[1])["position"], right) - dot(obj(start, order[0])["position"], right) > EPS,
            "ambiguous left/right reset",
        )
        target = order[side == "right"]
        require(target == c.get("expected_target", target), "reset target conflicts with language")
        wrong = next(k for k in drinks if k != target)
        out.invariant("other_bottle_not_grasped", lambda f: not any(held(f, h, wrong) for h in HANDS))
    else:
        stocked = [
            k for k in drinks if on(start, k, "shelf", True) and contained(c, start, k, "shelf", volume=True)
        ]
        require(len(stocked) == 1, "expected one initially stocked bottle")
        target = stocked[0]
        new = next(k for k in drinks if k != target)
        require(on(start, new, "table", True) and upright(start, new), "new stock must start on table")
        require(target == c.get("expected_old", target), "old stock conflicts with reset")
    withdrawal = None
    if t in ("F", "L1", "L2"):
        grasp, withdrawal, hand = take_out(c, fs, target, t != "L2", op)
        out.event("selected_bottle", grasp, hand=hand, object=target)
        out.event("bottle_and_hand_exited", withdrawal, hand=hand, object=target)
    if t == "F":
        out.final("target_in_green", lambda f: bottle_in(c, f, target, "green"), object=target)
        return
    if t == "L1":

        def paired(f):
            return (
                all(bottle_in(c, f, k, "service") for k in ("cup", target))
                and 0.02 - EPS <= edge_gap(f, "cup", target) <= 0.08 + EPS
            )

        pair_at = find(fs, paired, withdrawal) if withdrawal is not None else None
        out.event("set_assembled", pair_at)
        out.event("closed_after_pairing", close_after(c, fs, pair_at))
        out.final("set_and_door_stable", lambda f: paired(f) and closed(c, f))
        return
    if t == "T5":
        require(start["door"]["angle"] >= angle, "restocking requires initially open door")
        out.invariant(
            "old_bottle_stayed_put",
            lambda f: math.dist(obj(start, target)["position"], obj(f, target)["position"]) <= 0.02 + EPS,
        )
        at, hand = inserted(c, fs, new, 0, True)
        out.event("stocked_with_held_door", at, hand=hand, object=new)
        out.final(
            "adjacent_upright_stock",
            lambda f: all(
                on(f, k, "shelf", True)
                and upright(f, k)
                and contained(c, f, k, "shelf", volume=True)
                and stable(f, k)
                for k in drinks
            )
            and 0.01 - EPS <= edge_gap(f, *drinks) <= 0.05 + EPS,
        )
        return
    require(contained(c, start, target, "slot", "base"), "original stock starts outside slot")

    def new_in_slot(f):
        return (
            on(f, new, "shelf", True)
            and contained(c, f, new, "shelf", volume=True)
            and contained(c, f, new, "slot", "base")
            and stable(f, new)
            and upright(f, new)
        )

    stock_first = find(fs, new_in_slot)
    at, hand = inserted(c, fs, new, withdrawal if withdrawal is not None else len(fs), False)
    out.event(
        "vacated_slot_restocked",
        at if withdrawal is not None and stock_first is not None and stock_first > withdrawal else None,
        hand=hand,
        object=new,
    )
    out.invariant(
        "food_box_stayed_put",
        lambda f: math.dist(obj(f, "box")["position"], obj(start, "box")["position"]) <= 0.02 + EPS,
    )
    out.final("old_bottle_at_pickup", lambda f: bottle_in(c, f, target, "pickup"), object=target)
    out.final("new_bottle_in_slot", new_in_slot, object=new)
    ready = (
        find(fs, lambda f: new_in_slot(f) and bottle_in(c, f, target, "pickup"), at)
        if at is not None
        else None
    )
    out.event("door_closed_after_restock", close_after(c, fs, ready))
    out.final("door_and_hands_clear", lambda f: closed(c, f))


TASK_FUNCTIONS.update(dict.fromkeys(("F", "U3", "T5", "L1", "L2"), fridges))


def middle_grip(f, h):
    b = obj(f, "cucumber")
    ps = contacts(f, h + ".pad1", "cucumber"), contacts(f, h + ".pad2", "cucumber")
    proj = [dot(v, b["axis"]) for v in b["vertices"]]
    center = dot(b["position"], b["axis"])
    return b["relative_speed"][h] < 0.02 and all(
        any(abs(dot(p, b["axis"]) - center) <= (max(proj) - min(proj)) / 4 + EPS for p in contact)
        for contact in ps
    )


def crosses(c, f):
    a, b = c["cut_line"]
    v = polygon(obj(f, "cucumber")["vertices"])
    return on(f, "cucumber", "board") and intersect(v, [a, b]) and not touch(f, "cucumber")


def clear_prep(c, f, h):
    seg = c["cut_line"]
    hull = polygon(f["hands"][h]["vertices"])
    if intersect(hull, seg):
        return False
    distance = min(
        [dist_seg(p, *seg) for p in hull] + [dist_seg(p, a, b) for p in seg for a, b in edges(hull)]
    )
    return distance >= 0.05 - EPS


def prep(t, c, fs, out):
    aide = c["prep_hand"]
    tool = c["tool_hand"]
    require(other(aide) == tool, "prep and tool hands must be distinct")
    a, b = c["cut_line"]
    vector(a, 2)
    vector(b, 2)
    require(math.dist(a, b) > 0, "empty cutting mark")
    moved = prepared = acquired = hit = None
    peak_z = previous_z = None
    previous_grip = None
    for i, f in enumerate(fs):
        if moved is None and middle_grip(f, aide):
            body = obj(f, "cucumber")
            if previous_grip is not None and (
                math.dist(previous_grip["position"], body["position"]) > 0.0001
                or math.dist(previous_grip["axis"], body["axis"]) > 0.001
            ):
                moved = i
            previous_grip = body if previous_grip is None else previous_grip
        else:
            previous_grip = None
        if moved is not None and prepared is None and crosses(c, f) and clear_prep(c, f, aide):
            prepared = i
        active = (
            prepared is not None
            and crosses(c, f)
            and clear_prep(c, f, aide)
            and pads(f, tool, "knife.handle")
            and obj(f, "knife")["relative_speed"][tool] < 0.02
            and set(obj(f, "knife")["supports"]) <= {"cucumber", "board"}
        )
        if not active:
            peak_z = previous_z = None
            continue
        if acquired is None:
            acquired = i
        z = obj(f, "knife")["blade_ref"][2]
        if previous_z is None or z > previous_z + EPS:
            peak_z = z
        points_hit = contacts(f, "knife.blade", "cucumber")
        if (
            hit is None
            and previous_z is not None
            and z < previous_z - EPS
            and peak_z - z >= 0.005 - EPS
            and not contacts(fs[i - 1], "knife.blade", "cucumber")
            and any(dist_seg(p, a, b) <= 0.015 + EPS for p in points_hit)
        ):
            hit = i
        previous_z = z
    out.event("cucumber_manipulated", moved, hand=aide, object="cucumber")
    out.event("cucumber_prepared_and_hand_clear", prepared, hand=aide, object="cucumber")
    out.event("knife_handle_acquired", acquired, hand=tool, object="knife")
    out.invariant(
        "no_held_blade_robot_contact",
        lambda f: not touch(f, "knife.blade")
        and not (pads(f, tool, "knife.handle") and contacts(f, "robot", "knife.blade")),
    )
    out.event("blade_contact_at_mark", hit, hand=tool, object="cucumber")
    after = hit
    if t == "L3":

        def carrot_ready(f):
            return aligned(c, f, "carrot") and on(f, "carrot", "board") and stable(f, "carrot")

        moved_to_zone = find(fs, lambda f: placed(c, f, "cucumber", "ready"))
        carrot = find(fs, carrot_ready)
        out.event(
            "first_portion_ready",
            moved_to_zone if hit is not None and moved_to_zone is not None and moved_to_zone > hit else None,
        )
        out.event(
            "second_portion_aligned",
            carrot if moved_to_zone is not None and carrot is not None and carrot > moved_to_zone else None,
        )
        out.invariant(
            "tomato_stayed_put",
            lambda f: math.dist(obj(fs[0], "tomato")["position"], obj(f, "tomato")["position"]) <= 0.02 + EPS,
        )
        out.final("final_portions", lambda f: placed(c, f, "cucumber", "ready") and carrot_ready(f))
        after = carrot
    returned = next(
        (
            i
            for i in range(1, len(fs))
            if after is not None and i > after and not tool_home(c, fs[i - 1]) and tool_home(c, fs[i])
        ),
        None,
    )
    out.event("returned_tool_after_operation", returned)
    out.final("tool_stable_in_outline", lambda f: tool_home(c, f))


TASK_FUNCTIONS.update(dict.fromkeys(("C", "L3"), prep))
