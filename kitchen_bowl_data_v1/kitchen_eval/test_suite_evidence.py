"""Positive and near-miss sensor traces. These are observer tests, not robot demonstrations."""

import unittest

from .catalog import load_catalog
from .scoring import evaluate
from .suite_evidence import SuiteObserver, TOMATOES

LEFT, RIGHT = TOMATOES
TASKS = load_catalog()
CONTAINERS = ("Plate", "BowlSmall", "BowlLarge", "WashBasin", "Pot", "Sink")


def cut_event(parent, pieces):
    return dict(
        parent=parent,
        pieces=pieces,
        valid=True,
        blades=["Blade1"],
        first_impulse_Ns=0.001,
        height=0.07,
        travel_m=0.06,
        peak_alignment_m=0.005,
    )


class Trace:
    def __init__(self, task):
        self.task = task
        self.t = 0.0
        self.observer = SuiteObserver(task)
        self.frames = []
        self.units = {
            n: [x, y, z, 0.0, 0.0]
            for n, (x, y, z) in {
                LEFT: (1.893, 0.985, 0.895),
                RIGHT: (2.027, 0.985, 0.895),
                "Apple": (0.844, 2.082, 0.75),
                "Pear": (0.896, 2.218, 0.75),
                "Pot": (0.876, 1.614, 0.851),
                "Plate": (1.565, 0.932, 0.750),
                "WashBasin": (1.565, 0.932, 0.753),
                "BowlLarge": (1.565, 0.932, 0.758),
                "BowlSmall": (1.565, 0.932, 0.779),
                "Dicer": (1.218, 0.954, 0.777),
                "SaltShaker": (1.105,2.055,.756),
                "SugarJar": (1.105,2.198,.756),
                "SugarLid": (1.105,2.198,.806),
                "SeasoningTray": (1.105,2.140,.750),
            }.items()
        }
        self.active = {LEFT, RIGHT, "Apple", "Pear"}
        self.support = set()
        self.contents = {n: set() for n in CONTAINERS}
        self.touched = set()
        self.events = []
        self.ears = {"left": None, "right": None}
        self.hands = {"left": [], "right": []}
        self.door_hands = []
        self.angle = 0.0
        self.on = False
        self.water = {"source_body": "WaterBowl", "water_ready": False, "pot_ml": 0.}
        self.seen_heat = False
        self.dose = {}
        self.season = dict(salt_lifted=False, salt_held=False, salt_in_tray=True, pot_step_g=0.,
                           jar_open=False, picked_ids=[], deposited_ids=[], deposit_food_ids={}, jar_ids=[], pot_ids=[],
                           lid_reclosed=False)
        for n, base in (
            (LEFT, "Shelf"),
            (RIGHT, "Shelf"),
            ("Apple", "TableB"),
            ("Pear", "TableB"),
            ("Pot", "Trivet"),
            ("Plate", "TableA"),
            ("WashBasin", "Plate"),
            ("BowlLarge", "WashBasin"),
            ("BowlSmall", "BowlLarge"),
            ("Dicer", "Board"),
        ):
            self.place(n, base)
        self.tick()

    def place(self, n, base=None):
        self.support = {(a, b) for a, b in self.support if a != n}
        for items in self.contents.values():
            items.discard(n)
        if base is not None:
            self.support.add((n, base))
        if base in self.contents:
            self.contents[base].add(n)

    def tick(self, dt=0.25, **overrides):
        thermal_items = {}
        for n in self.active:
            heating = self.on and ("Pot", "Trivet") in self.support and n in self.contents["Pot"]
            dose, state = self.dose.get(n, (0.0, "raw"))
            self.seen_heat |= heating
            thermal_items[n] = dict(
                state=state, dose_s=dose, heating=heating, in_pot=n in self.contents["Pot"]
            )
        x, y = self.units["Dicer"][:2]
        f = dict(
            bodies=self.units,
            support=self.support,
            touched=self.touched,
            board_bounds_xy=(1.04, 0.75, 1.34, 1.15),
            dicer_bounds_xy=(x - 0.07, y - 0.07, x + 0.07, y + 0.07),
            contents=self.contents,
            angle_deg=self.angle,
            door_hands=self.door_hands,
            hands=self.hands,
            pot_ears=self.ears,
            target_tomato=RIGHT,
            cuts=self.events,
            active_foods=self.active,
            seasoning=dict(self.season, food_ids=sorted(self.contents["Pot"] & self.active)),
            water=self.water,
            thermal=dict(
                stove_on=self.on,
                pot_supported=("Pot", "Trivet") in self.support,
                off_after_heat=self.seen_heat and not self.on,
                items=thermal_items,
            ),
        )
        f.update(overrides)
        self.frames.append(dict(t=self.t, values=self.observer.sample(self.t, f)))
        self.events = []
        self.t = round(self.t + dt, 5)
        return self.frames[-1]["values"]

    def take(self, name, opposite=True):
        self.angle = 65.0
        self.hands = {"left": [name], "right": []}
        self.door_hands = ["right" if opposite else "left"]
        self.tick()
        self.place(name)
        self.units[name][1] = 1.13
        self.tick()
        self.hands = {"left": [], "right": []}
        self.door_hands = []

    def shut(self):
        self.angle = 0.0
        self.tick()

    def cut(self, name, valid=True):
        self.place(name, "Board")
        self.tick()
        ids = [f"{name}W{i}" for i in range(1, 7)]
        self.events = [cut_event(name, ids if valid else ids[:5] + [ids[0]])]
        self.active.remove(name)
        self.place(name)
        for n in ids:
            self.active.add(n)
            self.units[n] = [1.22, 0.95, 0.78, 0.0, 0.0]
            self.place(n, "Board")
        self.tick()
        return ids

    def fill(self, amount=80.):
        self.water = {"source_body": "WaterBowl", "water_ready": amount >= 80., "pot_ml": amount}
        return self.tick()

    def heat(self, ids, state="soft"):
        self.on = True
        for n in ids:
            self.place(n, "Pot")
            self.dose[n] = (8.0, "soft") if state == "soft" else (35.0, state)
        self.tick()

    def salt(self):
        self.season.update(salt_lifted=True, salt_held=True, salt_in_tray=False)
        self.tick()
        self.season["pot_step_g"] = .13
        self.tick()
        self.season.update(salt_lifted=False, salt_held=False, salt_in_tray=True, pot_step_g=0.)
        self.tick()

    def sugar(self):
        cube = "SugarCube1"
        self.season["jar_open"] = True
        self.tick()
        self.season["picked_ids"] = [cube]
        self.tick()
        self.season.update(jar_open=False, lid_reclosed=True, jar_ids=["SugarCube2","SugarCube3"])
        self.units[cube] = [*self.units["Pot"][:3], 0., 0.]
        self.season.update(pot_ids=[cube], deposited_ids=[cube],
                           deposit_food_ids={cube: sorted(self.contents["Pot"] & self.active)})
        self.place(cube, "Pot")
        self.tick()

    def off(self):
        self.on = False
        self.tick()

    def transport(self, vessel, start, end, cargo, dest, spill=False, two_hands=False):
        self.units[vessel][:3] = start
        self.place(vessel, "Trivet" if vessel == "Pot" else "TableA")
        for n in cargo:
            self.place(n, vessel)
        if two_hands:
            self.ears = {"left": "ear1", "right": "ear2"}
        self.tick()
        self.place(vessel)
        for i in range(1, 17):
            self.units[vessel] = [*(a + (b - a) * i / 16 for a, b in zip(start, end)), 0.8, 0.0]
            if i == 9 and spill:
                if two_hands:
                    self.ears["right"] = "ear1"
                else:
                    self.place(cargo[0])
            elif i == 10 and spill:
                if two_hands:
                    self.ears["right"] = "ear2"
                else:
                    self.place(cargo[0], vessel)
            self.tick(dt=0.15)
        self.units[vessel][3] = 0.0
        self.place(vessel, dest)
        self.tick()
        self.ears = {"left": None, "right": None}

    def result(self):
        self.tick()
        self.tick()
        return evaluate(TASKS[self.task], dict(task=self.task, frames=self.frames, ended=True))["final"]


def run(task, bad, extra_support=None):
    x = Trace(task)
    if task == "A1":
        x.place("Pear", "Plate" if bad else "TableA")
    elif task == "A2":
        x.cut("Apple", not bad)
    elif task == "A3":
        ids = x.cut("Apple")
        for i, n in enumerate(ids):
            x.place(n, "BowlLarge" if i < (4 if bad else 3) else "BowlSmall")
        for vessel in ("BowlLarge", "BowlSmall"):
            x.place(vessel, "TableA")
    elif task == "A4":
        x.place("BowlLarge", "TableA")
        ids = x.cut("Pear")
        x.transport("WashBasin", (1.54, 0.93, 0.75), (0.2, 2.7, 0.75), ids, "Sink", spill=bad)
    elif task == "B1":
        x.place("BowlSmall", "TableA")
        if bad:
            x.touched.add("BowlSmall")
    elif task == "B2":
        x.place("WashBasin", "TableA")
        if bad:
            x.place("Dicer", "Plate")
    elif task == "B3":
        for n in x.cut("Apple"):
            x.place(n, "Plate")
        x.place("Pear", "Plate")
        x.place("Plate", "TableB")
        if bad:
            x.dose["Pear"] = (0.9, "warming")
    elif task == "B4":
        for n in TOMATOES:
            x.take(n)
        x.shut()
        x.heat([LEFT])
        x.off()
        x.place(LEFT, "Plate")
        x.place(RIGHT, "Plate")
        if bad:
            x.dose[RIGHT] = (0.9, "warming")
    elif task == "C1":
        x.take(LEFT)
        x.shut()
        x.place(RIGHT if bad else LEFT, "TableA")
    elif task == "C2":
        x.angle = 60.0
        x.units["Pear"][:3] = [1.96, 1.13, 0.895]
        x.tick()
        if bad:
            x.shut()
        x.units["Pear"][1] = 0.985
        x.place("Pear", "Shelf")
        x.tick()
        x.shut()
    elif task == "C3":
        n = LEFT if bad else RIGHT
        x.take(n)
        x.shut()
        for p in x.cut(n):
            x.place(p, "BowlSmall")
    elif task == "C4":
        for n in TOMATOES:
            x.take(n, opposite=n != RIGHT or not bad)
            x.place(n, "Board")
        x.shut()
        x.units["Dicer"][:2] = [1.65, 0.85]
        x.place("Dicer", "TableA")
    elif task == "D1":
        x.fill()
        x.take(LEFT)
        x.shut()
        x.heat([LEFT])
        x.salt()
        x.off()
        if bad:
            x.dose[LEFT] = (36.0, "overdone")
    elif task == "D2":
        x.ears = {"left": "ear1", "right": "ear1" if bad else "ear2"}
        x.tick()
        x.place("Pot")
        x.units["Pot"][2] += 0.1
        x.tick()
        x.ears = {"left": None, "right": None}
        x.place("Pot", "TableB")
    elif task in ("D3", "D4", "E2", "E4"):
        x.take(LEFT)
        x.shut()
        tom = x.cut(LEFT)
        if task == "D3":
            x.fill()
            apple = x.cut("Apple")
            if bad:
                x.place(apple[0], "Pot")
                x.tick()
                x.place(apple[0], "Board")
                x.tick()
            x.heat(tom)
            x.heat(apple)
            x.sugar()
            x.off()
        elif task == "D4":
            x.heat(tom)
            x.salt()
            x.off()
            x.transport(
                "Pot", (0.876, 1.61, 0.851), (1.56, 0.93, 0.75), tom, "TableA", spill=bad, two_hands=True
            )
        elif task == "E2":
            x.heat(tom[3:])
            x.off()
            for i, n in enumerate(tom):
                x.place(n, "Plate" if i < 3 else "BowlSmall")
            if bad:
                x.place(tom[0], "BowlSmall")
                x.place(tom[3], "Plate")
        else:
            x.place("BowlSmall", "TableA")
            for fruit in ("Apple", "Pear"):
                for n in x.cut(fruit):
                    x.place(n, "Plate")
            x.place("WashBasin", "TableA")
            x.place("BowlLarge", "TableA")
            x.heat(tom)
            x.off()
            for n in tom:
                x.place(n, "BowlLarge")
            if bad:
                x.place("Dicer", "Plate")
    elif task == "E1":
        x.take(LEFT)
        x.shut()
        x.place("BowlSmall", "TableA")
        x.place(LEFT, "BowlSmall")
        if bad:
            x.angle = 20.0
    elif task == "E3":
        x.place("BowlSmall", "TableA")
        for n in TOMATOES:
            x.take(n)
        x.shut()
        x.transport("BowlLarge", (1.56, 0.93, 0.77), (0.9, 1.67, 0.75), list(TOMATOES), "TableB")
        if bad:
            x.place(LEFT, "TableB")
            x.tick()
        for n in TOMATOES:
            x.place(n, "Pot")
    if extra_support is not None:
        x.support.add(extra_support)
    return x.result()


class SuiteEvidenceTests(unittest.TestCase):
    def test_cooking_water_requires_the_dedicated_source_body(self):
        for task in ("D1", "D3"):
            for source in ("BowlLarge", "MeasuringCup", None):
                with self.subTest(task=task, source=source):
                    x = Trace(task)
                    x.take(LEFT)
                    x.water = {"pot_ml": 100., "water_ready": True}
                    if source is not None:
                        x.water["source_body"] = source
                    if task == "D1":
                        x.heat([LEFT])
                        goals = ("heat", "soft_pot")
                    else:
                        tomato, apple = x.cut(LEFT), x.cut("Apple")
                        x.heat(tomato)
                        x.heat(apple)
                        goals = ("base", "add", "dish")
                    values = x.result()["states"]
                    self.assertIsNone(values["water"])
                    for goal in goals:
                        self.assertIsNone(values[goal], goal)

    def test_final_substep_can_prove_water_and_effective_heat_together(self):
        from .cooking import ThermalClock

        x = Trace("D1")
        x.take(LEFT)
        x.place(LEFT, "Pot")
        x.shut()
        clock = ThermalClock({LEFT: ("tomato", "whole")}, water_required=True)
        dt = 1 / 120
        # On an already-lit stove a 90 mL/s pour takes 2/3 of this tick
        # to reach 80 mL from 79.5. Only the remaining 1/3 heats the tomato.
        for pot_ml, wet_dt in ((79.5, 0.), (80.25, dt / 3)):
            x.water = {"source_body": "WaterBowl", "pot_ml": pot_ml, "water_ready": pot_ml >= 80.}
            thermal = clock.advance(dt, 55., True, {LEFT}, wet_dt_s=wet_dt)
            values = x.tick(dt=dt, thermal=thermal)
            final = evaluate(TASKS["D1"], dict(task="D1", frames=x.frames, ended=True))["final"]
            self.assertIs(values["heat"], wet_dt > 0.)
            self.assertIs(final["states"]["water"], pot_ml >= 80.)
            self.assertIs(final["states"]["heat"], wet_dt > 0.)

    def test_late_water_cannot_convert_prior_dry_heat_into_wet_cooking(self):
        for task in ("D1", "D3"):
            with self.subTest(task=task):
                x = Trace(task)
                x.take(LEFT)
                x.shut()
                x.fill(79.)
                if task == "D1":
                    x.heat([LEFT])
                    x.salt()
                    goals = ("heat", "soft_pot")
                else:
                    tomato, apple = x.cut(LEFT), x.cut("Apple")
                    x.heat(tomato)
                    x.heat(apple)
                    x.sugar()
                    goals = ("base", "add", "dish")
                x.off()
                x.fill()
                result = x.result()
                for key in goals:
                    self.assertIs(result["states"][key], False, key)
                self.assertIs(result["states"]["water"], True)
                self.assertIs(result["success"], False)

    def test_losing_water_after_cooking_loses_wet_dish_only(self):
        for task in ("D1", "D3"):
            with self.subTest(task=task):
                x = Trace(task)
                x.take(LEFT)
                x.shut()
                x.fill()
                if task == "D1":
                    x.heat([LEFT])
                    x.salt()
                    dish = "soft_pot"
                else:
                    tomato, apple = x.cut(LEFT), x.cut("Apple")
                    x.heat(tomato)
                    x.heat(apple)
                    x.sugar()
                    dish = "dish"
                x.off()
                self.assertTrue(x.result()["success"])
                x.fill(0.)
                final = x.result()
                self.assertEqual({k for k, v in final["states"].items() if v is not True}, {dish})

    def test_missing_water_during_cooking_preserves_uncertainty_after_topup(self):
        for task in ("D1", "D3"):
            with self.subTest(task=task):
                x = Trace(task)
                x.take(LEFT)
                x.shut()
                x.water = None
                if task == "D1":
                    x.heat([LEFT])
                    goals = ("heat", "soft_pot")
                else:
                    tomato, apple = x.cut(LEFT), x.cut("Apple")
                    x.heat(tomato)
                    x.heat(apple)
                    goals = ("base", "add", "dish")
                x.off()
                x.fill()
                states = x.result()["states"]
                for key in goals:
                    self.assertIsNone(states[key], key)
                self.assertIs(states["water"], True)

    def test_d2_empty_pot_requires_observed_zero_water_through_lift_and_delivery(self):
        for water, expected in (({"water_ready": False, "pot_ml": 2.}, False), (None, None)):
            with self.subTest(water=water):
                x = Trace("D2")
                x.water = water
                x.ears = {"left": "ear1", "right": "ear2"}
                x.tick()
                x.place("Pot")
                x.units["Pot"][2] += .08
                x.tick()
                x.ears = {"left": None, "right": None}
                x.place("Pot", "TableB")
                states = x.result()["states"]
                self.assertIs(states["lift"], expected)
                self.assertIs(states["pot_b"], expected)

    def test_independent_placements_reject_shared_upward_load(self):
        for task, criterion, vessel, extra in (
            ("A3", "bowls_ready", "BowlLarge", "Plate"),
            ("A4", "sink", "WashBasin", "BowlLarge"),
            ("B1", "small_a", "BowlSmall", "Plate"),
            ("B2", "plate_a", "Plate", "Dicer"),
            ("B2", "basin_a", "WashBasin", "Dicer"),
            ("B3", "plate_b", "Plate", "Dicer"),
            ("D2", "pot_b", "Pot", "Trivet"),
            ("D4", "served", "Pot", "Dicer"),
            ("E1", "bowl", "BowlSmall", "Plate"),
            ("E3", "park", "BowlLarge", "Pot"),
            ("E4", "cold_plate", "Plate", "Dicer"),
            ("E4", "hot_bowl", "BowlLarge", "Dicer"),
        ):
            with self.subTest(task=task, criterion=criterion):
                final = run(task, False, (vessel, extra))
                self.assertIs(final["states"][criterion], False)
                self.assertIs(final["success"], False)

    def test_bowl_shared_load_loss_and_recovery_with_payload(self):
        x = Trace("B1")
        x.place("BowlSmall", "TableA")
        x.place("Apple", "BowlSmall")
        x.tick(dt=0.21)
        self.assertTrue(x.tick()["small_a"])
        x.support.add(("BowlSmall", "Plate"))
        self.assertFalse(x.tick()["small_a"])
        x.support.remove(("BowlSmall", "Plate"))
        self.assertFalse(x.tick(dt=0.1)["small_a"])
        self.assertFalse(x.tick(dt=0.1)["small_a"])
        values = x.tick()
        self.assertTrue(values["small_a"])
        self.assertTrue(values["large_basin"])

    def test_positive_and_near_miss_for_each_task(self):
        failures = {
            "A1": "pear_a",
            "A2": "cut_apple",
            "A3": "large_three",
            "A4": "carry_batch",
            "B1": "small_a",
            "B2": "plate_a",
            "B3": "pear_whole",
            "B4": "raw_other",
            "C1": "serve",
            "C2": "close",
            "C3": "take_target",
            "C4": "supported",
            "D1": "soft_pot",
            "D2": "lift",
            "D3": "add",
            "D4": "carry",
            "E1": "close",
            "E2": "raw_plate",
            "E3": "unload",
            "E4": "cold_plate",
        }
        self.assertEqual(set(failures), set(TASKS))
        for task, criterion in failures.items():
            with self.subTest(task=task):
                passed, failed = run(task, False), run(task, True)
                self.assertIs(passed["success"], True, passed["states"])
                self.assertIs(failed["success"], False, failed["states"])
                self.assertIs(failed["states"][criterion], False)
                if task == "D3":
                    self.assertTrue(failed["states"]["dish"])

    def test_seasoning_requires_dish_at_delivery_and_allows_recovery(self):
        x = Trace("D3")
        x.take(LEFT)
        tomato = x.cut(LEFT)
        apple = x.cut("Apple")
        x.sugar()
        x.heat(tomato)
        x.heat(apple)
        self.assertIs(x.tick()["sugar_pot"], False)
        x.place("SugarCube1")
        x.season.update(pot_ids=[], deposited_ids=[])
        x.tick()
        x.sugar()
        self.assertIs(x.tick()["sugar_pot"], True)
        x.season.update(pot_ids=["SugarCube1", "SugarCube2"])
        self.assertIs(x.tick()["sugar_pot"], False)

    def test_d1_uses_the_same_whole_tomato_for_salt_and_thermal_evidence(self):
        x = Trace("D1")
        x.fill()
        x.take(LEFT)
        x.place(LEFT, "Pot")
        x.tick()
        x.salt()
        x.place(LEFT, "Shelf")
        x.take(RIGHT)
        x.heat([RIGHT])
        self.assertIs(x.tick()["heat"], False)
        self.assertIs(x.tick()["soft_pot"], False)

    def test_sugar_dish_must_remain_in_the_pot(self):
        x = Trace("D3")
        x.take(LEFT)
        tomato, apple = x.cut(LEFT), x.cut("Apple")
        x.heat(tomato)
        x.heat(apple)
        x.sugar()
        self.assertTrue(x.tick()["sugar_pot"])
        x.place(apple[0], "TableB")
        self.assertFalse(x.tick()["sugar_pot"])

    def test_salt_dose_delivered_before_tomato_does_not_season_later_food(self):
        for task in ("D1", "D4"):
            with self.subTest(task=task):
                x = Trace(task)
                x.take(LEFT)
                items = [LEFT] if task == "D1" else x.cut(LEFT)
                x.salt()
                x.heat(items)
                self.assertIs(x.tick()["salt_pour"], False)
                x.salt()
                self.assertIs(x.tick()["salt_return"], True)

    def test_touching_an_early_cube_or_losing_contact_does_not_redate_its_release(self):
        x = Trace("D3")
        x.take(LEFT)
        tom, apple = x.cut(LEFT), x.cut("Apple")
        x.sugar()
        x.season["deposit_food_ids"] = {"SugarCube1": []}
        x.season["deposited_ids"] = []
        x.touched.add("SugarCube1")
        x.heat(tom)
        x.heat(apple)
        x.touched.clear()
        x.season["deposited_ids"] = ["SugarCube1"]
        x.tick()
        self.assertIs(x.tick()["sugar_pot"], False)

    def test_d4_only_held_dose_with_all_six_target_wedges_counts(self):
        x = Trace("D4")
        x.take(LEFT)
        tomato = x.cut(LEFT)
        x.heat(tomato)
        x.season.update(salt_lifted=True, salt_held=True, salt_in_tray=False)
        x.tick()
        x.heat(tomato)
        x.season["pot_step_g"] = .07
        self.assertFalse(x.tick()["salt_pour"])
        x.place(tomato[-1], "BowlLarge")
        self.assertFalse(x.tick()["salt_pour"])
        x.place(tomato[-1], "Pot")
        x.season["salt_held"] = False
        self.assertFalse(x.tick()["salt_pour"])
        x.season["salt_held"] = True
        self.assertTrue(x.tick()["salt_pour"])

    def test_missing_channel_preserves_unknown(self):
        for task, key, fields in (
            ("A2", "cut_apple", {"cuts": None}),
            ("B1", "large_basin", {"contents": None}),
            ("D1", "heat", {"thermal": None}),
            ("D1", "water", {"water": None}),
            ("D3", "water", {"water": {}}),
            ("D1", "salt_pour", {"seasoning": None}),
            ("D3", "sugar_pot", {"seasoning": None}),
            ("C4", "supported", {"hands": None}),
            ("D2", "lift", {"pot_ears": None}),
        ):
            with self.subTest(task=task):
                x = Trace(task)
                self.assertIsNone(x.tick(**fields)[key])

    def test_first_frame_is_copied_and_terminal_credit_can_be_lost(self):
        x = Trace("B1")
        x.place("BowlSmall", "TableA")
        x.tick()
        self.assertTrue(x.tick()["small_a"])
        x.touched.add("BowlSmall")
        self.assertFalse(x.tick()["small_a"])
        x.touched.clear()
        self.assertFalse(x.tick()["small_a"])
        self.assertTrue(x.tick()["small_a"])

    def test_cut_rejects_wrong_support_and_missing_actual_child(self):
        for mode in ("no-board", "missing-child"):
            x = Trace("A2")
            if mode == "missing-child":
                x.place("Apple", "Board")
                x.tick()
            ids = [f"AppleW{i}" for i in range(1, 7)]
            x.events = [cut_event("Apple", ids)]
            x.active.remove("Apple")
            x.active.update(ids if mode == "no-board" else ids[:-1])
            self.assertFalse(x.tick()["cut_apple"])

    def test_wrong_aperture_does_not_record_take(self):
        x = Trace("C1")
        x.angle = 50.0
        x.units[LEFT][0] = 2.5
        x.tick()
        x.units[LEFT][1] = 1.2
        self.assertFalse(x.tick()["take"])

    def test_sink_rim_and_incomplete_stroke(self):
        x = Trace("A4")
        x.place("WashBasin", "Sink")
        x.contents["Sink"].clear()  # rim carries the load, footprint extends outside the cavity
        x.tick()
        self.assertFalse(x.tick()["sink"])
        a = Trace("A2")
        a.place("Apple", "Board")
        a.tick()
        ids = [f"AppleW{i}" for i in range(1, 7)]
        a.active.remove("Apple")
        a.active.update(ids)
        for n in ids:
            a.units[n] = list(a.units["Apple"])
        a.events = [dict(cut_event("Apple", ids), travel_m=0.001)]
        self.assertFalse(a.tick()["cut_apple"])


if __name__ == "__main__":
    unittest.main()
