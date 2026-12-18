"""Analytic offline fixtures. Motion between key states is intentionally synthetic."""

import copy
import math
import unittest
from itertools import product

from . import scorer


def box(pos, ext):
    return [[p + sign * e for p, sign, e in zip(pos, signs, ext)] for signs in product((-1, 1), repeat=3)]


def body(x=0, y=0, z=0.05, support="table", axis=(0, 0, 1), ext=(0.02, 0.02, 0.05)):
    pos = [x, y, z]
    verts = box(pos, ext)
    base = [v for v in verts if v[2] == z - ext[2]]
    supports = [support] if support else []
    return dict(
        position=pos,
        axis=list(axis),
        vertices=verts,
        base=base,
        supports=supports,
        base_supports=supports.copy(),
        speed=0.0,
        angular_speed=0.0,
        relative_speed={"left": 0.0, "right": 0.0},
    )


def pads(h, shape, point=(0.0, 0.0, 0.05)):
    return [dict(a=h + ".pad" + str(i), b=shape, point=list(point)) for i in (1, 2)]


def frame(**bodies):
    return dict(
        objects=bodies,
        contacts=[],
        violations=[],
        door=dict(angle=0.0, speed=0.0),
        hands={h: dict(vertices=box([0.4, 0.5, 0.1], [0.02, 0.02, 0.02])) for h in ("left", "right")},
    )


def ticks(*blocks):
    result = []
    for count, f in blocks:
        for _ in range(count):
            result.append(dict(f, tick=len(result)))
    return result


def region(x, y, dx=0.08, dy=0.08, lo=-0.01, hi=0.2):
    return [[x - dx, y - dy, lo], [x + dx, y + dy, hi]]


def config(f):
    return dict(
        inventory=list(f["objects"]),
        hand="right",
        mode="open",
        side="left",
        regions=dict(
            blue=region(0.5, 0),
            green=region(0.5, 0.5),
            yellow=region(0.5, -0.5),
            work=region(0, 0, 0.12, 0.12),
            parking=region(0.5, 0.5, 0.15, 0.15),
            tool=region(0.5, 0, 0.1, 0.2),
            service=region(0.5, 0.5, 0.2, 0.2),
            ready=region(0.5, -0.5),
            pickup=region(0.5, 0.5),
            sink=region(0.5, 0, 0.2, 0.2, -0.2, 0.1),
            dining=region(0, 0, 0.15, 0.15),
            shelf=region(0, -0.2, 0.25, 0.2, -0.02, 0.2),
            slot=region(0, -0.2),
        ),
        ring=[0.5, 0],
        line=[[0, -0.1], [0, 0.1]],
        cut_line=[[-0.1, 0], [0.1, 0]],
        tool_axis=[0, 1],
        diner_right=[1, 0],
        diner_back=[0, 1],
        front_right=[-1, 0],
        door_clear_angle=math.radians(45),
    )


def p_case(task):
    start = frame(bottle=body())
    grasp = frame(bottle=body(z=0.10, support=None))
    grasp["contacts"] = pads("right" if task == "P1" else "left", "bottle")
    both = copy.deepcopy(grasp)
    both["contacts"] += pads("right", "bottle")
    receiver = copy.deepcopy(grasp)
    receiver["contacts"] = pads("right", "bottle")
    place = frame(bottle=body(0.5))
    blocks = [(1, start), (1, grasp)]
    if task == "P2":
        blocks.extend([(1, both), (16, receiver)])
    return config(start), ticks(*blocks, (61, place))


class ScoringTests(unittest.TestCase):
    def test_pick_requires_specified_grip_lift_and_stable_release(self):
        cfg, fs = p_case("P1")
        self.assertTrue(scorer.score("P1", cfg, fs)["success"])
        fs[1]["contacts"] = []
        self.assertFalse(scorer.score("P1", cfg, fs)["success"])

    def test_handoff_cannot_bridge_a_supported_tick(self):
        cfg, fs = p_case("P2")
        self.assertTrue(scorer.score("P2", cfg, fs)["success"])
        fs[3]["objects"]["bottle"]["supports"] = ["box"]
        self.assertFalse(scorer.score("P2", cfg, fs)["success"])

    def test_corrupt_or_incomplete_trace_is_invalid(self):
        for corrupt in ("timestamp", "nan", "support", "inventory", "contact", "violation"):
            cfg, fs = p_case("P1")
            if corrupt == "timestamp":
                fs[1]["tick"] = 2
            if corrupt == "nan":
                fs[-1]["objects"]["bottle"]["speed"] = float("nan")
            if corrupt == "support":
                del fs[0]["objects"]["bottle"]["supports"]
            if corrupt == "inventory":
                cfg["inventory"].append("missing")
            if corrupt == "contact":
                del fs[0]["contacts"]
            if corrupt == "violation":
                fs[0]["violations"] = False
            with self.subTest(corrupt=corrupt):
                self.assertFalse(scorer.score("P1", cfg, fs)["valid"])

    def test_safety_and_elapsed_time_override_final_pose(self):
        cfg, fs = p_case("P1")
        fs[-1]["violations"] = ["forbidden_collision"]
        self.assertFalse(scorer.score("P1", cfg, fs)["success"])
        fs[-1]["violations"] = []
        fs += [dict(fs[-1], tick=i) for i in range(len(fs), 3602)]
        self.assertFalse(scorer.score("P1", cfg, fs)["success"])

    def test_no_stability_credit_for_59_intervals(self):
        cfg, fs = p_case("P1")
        self.assertFalse(scorer.score("P1", cfg, fs[:-1])["success"])


if __name__ == "__main__":
    unittest.main()


def surface_case(t):
    veggies = dict(carrot=body(0.01), tomato=body(-0.02), cucumber=body(0, 0.25))
    if t == "U1":
        s = frame(bottle=body(axis=(1, 0, 0)))
        m = copy.deepcopy(s)
        m["contacts"] = pads("left", "bottle")
        e = frame(bottle=body())
        wrong = frame(bottle=body(axis=(0, 0, -1)))
    if t in ("U2", "T4"):
        s = frame(plate=body())
        e = frame(plate=body(0.5))
        if t == "T4":
            s["objects"]["cup"] = body(0, 0, 0.15, "plate")
            e["objects"]["cup"] = body(0.5, 0, 0.15, "plate")
        m = copy.deepcopy(s)
        m["objects"]["plate"] = body(0.25)
        m["contacts"] = pads("left", "plate")
        if t == "T4":
            m["objects"]["cup"] = body(0.25, 0, 0.15, "plate")
        wrong = copy.deepcopy(m)
        wrong["objects"]["cup" if t == "T4" else "plate"]["supports"] = []
        wrong["objects"]["cup" if t == "T4" else "plate"]["base_supports"] = []
    if t == "U4":
        s = frame(cucumber=body(axis=(1, 0, 0), support="board"))
        e = frame(cucumber=body(axis=(0, -1, 0), support="board"))
        m = copy.deepcopy(s)
        m["contacts"] = pads("left", "cucumber")
        wrong = copy.deepcopy(s)
    if t == "U5":
        s = frame(knife=body(axis=(1, 0, 0)))
        e = frame(knife=body(0.5, axis=(0, 1, 0)))
        m = frame(knife=body(0.2, z=0.1, axis=(0, 1, 0), support=None))
        m["contacts"] = pads("left", "knife.handle")
        wrong = frame(knife=body(0.5, axis=(0, -1, 0)))
    if t == "T1":
        s = frame(plate=body(), cup=body(-0.2), bottle=body(-0.3))
        e = frame(plate=body(), cup=body(0.08), bottle=body(0.08, 0.10))
        wrong = frame(plate=body(), cup=body(0.08), bottle=body(0.08, -0.10))
        m = copy.deepcopy(s)
    if t == "T2":
        s = frame(**veggies)
        e = frame(carrot=body(0.45, 0.5), tomato=body(0.55, 0.5), cucumber=body(0, 0.25))
        m = copy.deepcopy(s)
        wrong = copy.deepcopy(m)
        wrong["objects"]["cucumber"] = body(0.1, 0.25)
    if t == "T3":
        s = frame(**veggies)
        e = frame(carrot=body(0.47, 0.5), cucumber=body(0.53, 0.5), tomato=body(0.5, -0.5))
        m = copy.deepcopy(s)
        wrong = copy.deepcopy(e)
        wrong["objects"]["tomato"] = body(0.5, 0.5)
    if t in ("S1", "S2"):
        s = frame(cup=body())
        e = frame(cup=body(0.45, 0, -0.05, "basin"))
        if t == "S2":
            s["objects"].update(cup2=body(0.07), plate=body(-0.05))
            e["objects"].update(cup2=body(0.55, 0, -0.05, "basin"), plate=body(0.5))
        m = copy.deepcopy(s)
        m["contacts"] = pads("left", "plate" if t == "S2" else "cup")
        if t == "S2":
            m["objects"]["plate"] = body(0.25)
        wrong = copy.deepcopy(e)
        wrong["objects"]["cup2" if t == "S2" else "cup"] = body(0.55, 0, 0.09, "rim")
    c = config(s)
    bad_mid = t in ("T4", "T2", "U2")
    return (
        c,
        ticks((1, s), (1, m), (61, e)),
        ticks((1, s), (1, wrong if bad_mid else m), (61, e if bad_mid else wrong)),
    )


class SurfaceTests(unittest.TestCase):
    def test_surface_tasks_and_counterexamples(self):
        for task in ("U1", "U2", "U4", "U5", "T1", "T2", "T3", "T4", "S1", "S2"):
            with self.subTest(task=task):
                cfg, good, bad = surface_case(task)
                result = scorer.score(task, cfg, good)
                self.assertTrue(result["success"], result)
                result = scorer.score(task, cfg, bad)
                self.assertTrue(result["valid"], result)
                self.assertFalse(result["success"], result)


def fridge_case(t):
    bodies = {"cup": body(0.5, 0.5)}
    if t != "U3":
        bodies = {"drink_a": body(0.12, -0.2, support="shelf"), "drink_b": body(-0.12, -0.2, support="shelf")}
    if t in ("T5", "L2"):
        bodies["drink_b"] = body(0.2, 0.4)
    if t == "L2":
        bodies["box"] = body(-0.2, -0.2, support="shelf")
    if t == "L1":
        bodies["cup"] = body(0.58, 0.5)
    s = frame(**bodies)
    c = config(s)
    c.update(front_y=0.0, side="left", door_clear_angle=0.75)
    c["regions"]["slot"] = region(0.12, -0.2)

    def state(previous, angle=0.8, hold=True, inside=False, carry=None, **updates):
        f = copy.deepcopy(previous)
        f["objects"].update(updates)
        f["door"] = {"angle": angle, "speed": 0.0}
        f["contacts"] = pads("left", "door.handle") if hold else []
        if carry:
            f["contacts"].extend(pads("right", carry))
        f["hands"]["right"]["vertices"] = box([0, -0.12 if inside else 0.5, 0.1], [0.02, 0.02, 0.02])
        return f

    a = state(s, angle=0.0)
    o = state(a)
    if t == "U3":
        return c, ticks((1, s), (1, a), (61, o)), ticks((1, s), (1, a), (60, o))
    seq = [(1, s), (1, a), (1, o)]
    if t == "T5":
        s["door"]["angle"] = 0.8
        seq = [(1, s), (1, o)]
    if t in ("F", "L1", "L2"):
        g = state(o, inside=True, carry="drink_a", drink_a=body(0.12, -0.12, 0.14, None))
        w = state(g, carry="drink_a", drink_a=body(0.12, 0.2, 0.14, None))
        placed = state(w, hold=False, drink_a=body(0.5, 0.5))
        seq.extend([(1, g), (1, w), (1, placed)])
    if t in ("T5", "L2"):
        prev = seq[-1][1]
        g = state(prev, carry="drink_b", drink_b=body(0.12, 0.15, 0.14, None))
        x = 0.04 if t == "T5" else 0.12
        entry = state(g, inside=True, carry="drink_b", drink_b=body(x, -0.2, 0.1, None))
        drop = state(entry, inside=True, drink_b=body(x, -0.2, support="shelf"))
        w = state(drop)
        seq.extend([(1, g), (1, entry), (1, drop), (1, w)])
    e = state(seq[-1][1], hold=False)
    if t in ("L1", "L2"):
        close = state(e, angle=0.0)
        e = state(close, angle=0.0, hold=False)
        seq.extend([(1, state(seq[-1][1])), (1, close)])
    seq.append((61, e))
    good = ticks(*seq)
    bad = copy.deepcopy(good)
    if t in ("F", "L1", "T5"):
        index = next(i for i, f in enumerate(bad) if min(p[1] for p in f["hands"]["right"]["vertices"]) < 0)
        bad[index]["contacts"] = [p for p in bad[index]["contacts"] if p["b"] != "door.handle"]
    else:
        bad[1]["objects"]["box"]["position"][0] += 0.04
    return c, good, bad


class FridgeTests(unittest.TestCase):
    def test_fridge_temporal_and_identity_evidence(self):
        for t in ("U3", "F", "L1", "T5", "L2"):
            with self.subTest(t=t):
                c, good, bad = fridge_case(t)
                r = scorer.score(t, c, good)
                self.assertTrue(r["success"], r)
                r = scorer.score(t, c, bad)
                self.assertTrue(r["valid"], r)
                self.assertFalse(r["success"], r)

    def test_closed_door_requires_actual_push_and_release(self):
        s = frame()
        s["door"]["angle"] = 0.85
        c = config(s)
        c.update(mode="close", front_y=0, inventory=["cup"])
        s["objects"]["cup"] = body(0.4, 0.4)
        g = copy.deepcopy(s)
        g["contacts"] = pads("left", "door.handle")
        q = copy.deepcopy(g)
        q["door"]["angle"] = 0.01
        e = copy.deepcopy(q)
        e["contacts"] = []
        self.assertTrue(scorer.score("U3", c, ticks((1, s), (1, g), (1, q), (61, e)))["success"])
        q["contacts"] = []
        g["contacts"] = []
        self.assertFalse(scorer.score("U3", c, ticks((1, s), (1, g), (1, q), (61, e)))["success"])


def prep_case(t):
    def cucumber(y, z=0.05, support="board"):
        return body(0, y, z, support, (0, 1, 0), (0.02, 0.06, 0.02))

    def knife(x, z, support="table"):
        b = body(x, 0, z, support, (0, 1, 0))
        b["blade_ref"] = [x, 0, z]
        return b

    s = frame(cucumber=cucumber(0.2), knife=knife(-0.2, 0.05), carrot=body(-0.3), tomato=body(0.25))
    c = config(s)
    c["prep_hand"] = "left"
    c["tool_hand"] = "right"
    g = copy.deepcopy(s)
    g["contacts"] = pads("left", "cucumber", [0, 0.2, 0.05])
    m = copy.deepcopy(g)
    m["objects"]["cucumber"] = cucumber(0, 0.08, None)
    m["contacts"] = pads("left", "cucumber")
    r = copy.deepcopy(m)
    r["contacts"] = []
    r["objects"]["cucumber"] = cucumber(0)
    h = copy.deepcopy(r)
    h["objects"]["knife"] = knife(0, 0.12, None)
    h["contacts"] = pads("right", "knife.handle")
    k = copy.deepcopy(h)
    k["objects"]["knife"] = knife(0, 0.1, None)
    k["contacts"].append(dict(a="knife.blade", b="cucumber", point=[0, 0, 0.07]))
    stages = [(1, s), (1, g), (1, m), (1, r), (1, h), (1, k)]
    if t == "L3":
        ready = copy.deepcopy(h)
        ready["objects"]["cucumber"] = body(0.5, -0.5)
        aligned = copy.deepcopy(ready)
        aligned["objects"]["carrot"] = body(support="board", axis=(0, 1, 0))
        stages.extend([(1, ready), (1, aligned)])
    e = copy.deepcopy(stages[-1][1])
    e["contacts"] = []
    e["objects"]["knife"] = knife(0.5, 0.05)
    stages.append((61, e))
    return c, ticks(*stages)


class PrepTests(unittest.TestCase):
    def test_valid_preparation_and_return_for_both_work_orders(self):
        for task in ("C", "L3"):
            c, fs = prep_case(task)
            res = scorer.score(task, c, fs)
            self.assertTrue(res["success"], res)

    def test_reject_wrong_or_uncontrolled_contact(self):
        for defect in (
            "handle",
            "off_mark",
            "insufficient_descent",
            "blade_robot",
            "prep_hand_near",
            "no_prep_grip",
        ):
            c, fs = prep_case("C")
            hit = fs[5]
            if defect == "handle":
                hit["contacts"][-1]["a"] = "knife.handle"
            if defect == "off_mark":
                hit["contacts"][-1]["point"][1] = 0.016
            if defect == "insufficient_descent":
                hit["objects"]["knife"]["blade_ref"][2] = 0.117
            if defect == "blade_robot":
                hit["contacts"].append(dict(a="robot.arm", b="knife.blade", point=[0, 0, 0.1]))
            if defect == "prep_hand_near":
                hit["hands"]["left"]["vertices"] = box([0, 0, 0.1], [0.02, 0.02, 0.02])
            if defect == "no_prep_grip":
                fs[1]["contacts"] = []
                fs[2]["contacts"] = []
            with self.subTest(defect=defect):
                r = scorer.score("C", c, fs)
                self.assertTrue(r["valid"], r)
                self.assertFalse(r["success"], r)

    def test_second_portion_cannot_arrive_before_first_contact(self):
        c, fs = prep_case("L3")
        fs[1]["objects"]["carrot"] = body(support="board", axis=(0, 1, 0))
        self.assertFalse(scorer.score("L3", c, fs)["success"])


class ContactEdgeTests(unittest.TestCase):
    def test_cut_can_load_the_cucumber_while_handle_is_controlled(self):
        c, fs = prep_case("C")
        fs[5]["objects"]["knife"]["supports"] = ["cucumber"]
        self.assertTrue(scorer.score("C", c, fs)["success"])

    def test_bottle_leaning_on_box_fails_upright(self):
        c, fs, _ = surface_case("U1")
        for f in fs[-61:]:
            f["contacts"] = [dict(a="bottle", b="box", point=[0, 0, 0.09])]
        self.assertFalse(scorer.score("U1", c, fs)["success"])

    def test_gap_between_opening_and_held_retrieval_rejects_door_inertia(self):
        c, fs, _ = fridge_case("F")
        disengaged = copy.deepcopy(fs[2])
        disengaged["contacts"] = []
        fs = fs[:3] + [disengaged, copy.deepcopy(fs[2])] + fs[3:]
        fs = [dict(f, tick=i) for i, f in enumerate(fs)]
        self.assertFalse(scorer.score("F", c, fs)["success"])

    def test_second_work_order_cannot_start_door_motion_before_pair_is_arranged(self):
        c, fs, _ = fridge_case("L1")
        # Door already closing when cup and bottle first form their set.
        fs[5]["door"] = {"angle": 0.60, "speed": -0.5}
        fs[5]["contacts"] = pads("left", "door.handle")
        fs[6]["door"] = {"angle": 0.45, "speed": -0.5}
        self.assertFalse(scorer.score("L1", c, fs)["success"])

    def test_entire_cup_strictly_below_basin_rim(self):
        c, fs, _ = surface_case("S1")
        for f in fs[-61:]:
            f["objects"]["cup"] = body(0.45, 0, 0.05, "basin")
        self.assertFalse(scorer.score("S1", c, fs)["success"])


class DiagnosticTests(unittest.TestCase):
    def test_grasp_without_withdrawal_gets_grasp_stage(self):
        c, fs, _ = fridge_case("F")
        r = scorer.score("F", c, fs[:4])
        self.assertFalse(r["success"])
        self.assertIsNotNone(r["stages"]["selected_bottle"])
        self.assertIsNone(r["stages"]["bottle_and_hand_exited"])

    def test_door_still_swinging_does_not_satisfy_open_hold(self):
        c, fs, _ = fridge_case("U3")
        for f in fs[-61:]:
            f["door"]["speed"] = 0.4
        self.assertFalse(scorer.score("U3", c, fs)["success"])

    def test_rubbing_blade_already_in_contact_is_not_a_new_hit(self):
        c, fs = prep_case("C")
        fs[4]["contacts"].append(dict(a="knife.blade", b="cucumber", point=[0, 0, 0.07]))
        self.assertFalse(scorer.score("C", c, fs)["success"])
