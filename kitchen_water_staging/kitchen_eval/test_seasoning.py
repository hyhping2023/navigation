"""Private seasoning sensor traces, using measured poses and physical contact pairs."""
import unittest

from . import seasoning


def pose(x, y, z, quat=(0, 0, 0, 1)):
    return [x, y, z, *quat]


class StationTrace:
    def __init__(self):
        self.station = seasoning.SeasoningStation()
        self.poses = {
            "Pot": pose(.4, 0, 0), "SeasoningTray": pose(0, 0, 0),
            "SaltShaker": pose(0, -.08, .006), "SugarJar": pose(0, .05, .006),
            "SugarLid": pose(0, .05, .056), "SugarCube1": pose(0, .023, .0225),
            "SugarCube2": pose(-.026, .066, .0225), "SugarCube3": pose(.026, .066, .0225),
        }
        self.contacts = {"support": [("SeasoningTray", "TableB"), ("SaltShaker", "SeasoningTray"),
                                     ("SugarLid", "SugarJar"), ("SugarJar", "SeasoningTray"),
                                     *((f"SugarCube{i}", "SugarJar") for i in (1, 2, 3))],
                         "hands": {"left": [], "right": []}, "touched": [], "contents": {"Pot": []}}
        self.hit = ("/World/KitchenFrame/Items/Pot/Colliders/Floor", .10)
        self.tick()

    def tick(self, dt=1/120):
        return self.station.step(dt, self.poses, self.contacts, lambda point, distance: self.hit)

    def move(self, name, xyz, parent=None, hand=None, quat=(0, 0, 0, 1)):
        self.poses[name] = pose(*xyz, quat)
        self.contacts["support"] = [(n,p) for n,p in self.contacts["support"] if n != name]
        if parent:
            self.contacts["support"].append((name,parent))
        for side in self.contacts["hands"]:
            self.contacts["hands"][side] = [n for n in self.contacts["hands"][side] if n != name]
        if hand:
            self.contacts["hands"][hand].append(name)
        self.contacts["touched"] = sum(self.contacts["hands"].values(), [])
        pot = self.contacts["contents"]["Pot"]
        if name in pot:
            pot.remove(name)
        if parent == "Pot":
            pot.append(name)
        return self.tick()

    def open(self):
        self.move("SugarLid", (0, .05, .056), "SugarJar", "left")
        return self.move("SugarLid", (0, .25, .10), hand="left")

    def extract(self, name="SugarCube1"):
        self.move(name, self.poses[name][:3], "SugarJar", "right")
        return self.move(name, (0,.05,.077), hand="right")

    def deposit(self, name="SugarCube1"):
        self.move(name, (.4,0,.11), hand="right")
        self.move(name, (.4,0,.10))
        return self.move(name, (.4,0,.018), "Pot")


class SeasoningTests(unittest.TestCase):
    def test_salt_requires_actual_unobstructed_interior_and_finite_inventory(self):
        tr = StationTrace()
        tr.move("SaltShaker", (0,-.08,.006), "SeasoningTray", "right")
        tr.move("SaltShaker", (0,-.08,.07), hand="right")
        self.assertTrue(tr.tick()["salt_lifted"])
        self.assertEqual(tr.tick()["pot_step_g"], 0)
        for x, hit in ((.5, tr.hit), (.4, ("/World/KitchenFrame/Items/Plate/Colliders/Floor", .03)),
                       (.4, ("/World/KitchenFrame/Items/Pot/LeftHandleColliders/Bar1", .10))):
            tr.hit = hit
            tr.move("SaltShaker", (x,0,.24), hand="right", quat=(1,0,0,0))
            s = tr.tick()
            self.assertGreater(s["spilled_g"], 0)
            self.assertEqual(s["pot_step_g"], 0)
        tr.hit = ("/World/KitchenFrame/Items/Pot/Colliders/Floor", .13)
        self.assertGreater(tr.tick()["pot_step_g"], 0)
        for _ in range(80):
            s = tr.tick(.25)
        self.assertEqual(s["remaining_g"], 0)
        self.assertEqual(s["pot_step_g"], 0)
        self.assertAlmostEqual(s["pot_g"] + s["spilled_g"], seasoning.SALT_FILL_G)
        self.assertFalse(tr.move("SaltShaker", (.11,0,.006), "SeasoningTray")["salt_in_tray"])
        self.assertTrue(tr.move("SaltShaker", (0,0,.006), "SeasoningTray")["salt_in_tray"])

    def test_catching_shaker_after_it_left_tray_does_not_count_as_lifting_it(self):
        tr = StationTrace()
        tr.move("SaltShaker", (.31,0,.06), "TableB")
        self.assertFalse(tr.move("SaltShaker", (.31,0,.14), hand="right")["salt_lifted"])

    def test_sugar_origin_grasp_aperture_release_and_reseat(self):
        tr = StationTrace()
        self.assertFalse(tr.tick()["lid_reclosed"])
        self.assertTrue(tr.open()["jar_open"])
        self.assertEqual(tr.extract()["picked_ids"], ["SugarCube1"])
        tr.move("SugarLid", (0,.05,.058), hand="left")
        self.assertFalse(tr.move("SugarLid", (.028,.05,.056), "SugarJar")["lid_reclosed"])
        tr.move("SugarLid", (0,.05,.058), hand="left")
        self.assertTrue(tr.move("SugarLid", (0,.05,.056), "SugarJar")["lid_reclosed"])
        self.assertEqual(tr.deposit()["deposited_ids"], ["SugarCube1"])
        self.assertEqual(tr.move("SugarCube1", (.4,0,.11), hand="right")["deposited_ids"], [])
        self.assertEqual(tr.move("SugarCube1", (0,.05,.0225), "SugarJar")["jar_ids"],
                         ["SugarCube1", "SugarCube2", "SugarCube3"])

    def test_sugar_false_open_false_extraction_and_unsupported_cube(self):
        tr = StationTrace()
        self.assertFalse(tr.move("SugarLid", (0,.25,.10))["jar_open"])
        self.assertEqual(tr.extract()["picked_ids"], [])
        tr = StationTrace()
        tr.open()
        self.assertEqual(tr.move("SugarCube1", (0,.05,.077), hand="right")["picked_ids"], [])
        self.assertEqual(tr.deposit()["deposited_ids"], [])
        tr = StationTrace()
        tr.open()
        tr.extract()
        tr.move("SugarCube1", (.25,0,.017), "TableB")
        self.assertEqual(tr.move("SugarCube1", (.4,0,.017), "Pot")["deposited_ids"], [])
        tr.move("SugarCube1", (.4,0,.08), hand="right")
        self.assertEqual(tr.move("SugarCube1", (.4,0,.045))["deposited_ids"], [])
        self.assertEqual(tr.move("SugarCube1", (.4,0,.017), "Pot")["deposited_ids"], ["SugarCube1"])

    def test_cube_in_a_bowl_nested_inside_pot_is_not_deposited_in_pot(self):
        tr = StationTrace()
        tr.open()
        tr.extract()
        tr.move("SugarCube1", (.4,0,.08), hand="right")
        tr.contacts["support"].append(("BowlSmall", "Pot"))
        tr.poses["SugarCube1"] = pose(.4,0,.035)
        tr.contacts["hands"]["right"].clear()
        tr.contacts["touched"].clear()
        tr.contacts["support"].append(("SugarCube1","BowlSmall"))
        tr.contacts["contents"]["Pot"] = ["BowlSmall", "SugarCube1"]
        self.assertEqual(tr.tick()["deposited_ids"], [])
        self.assertEqual(tr.tick()["pot_ids"], [])

    def test_regrasping_a_delivered_cube_while_still_supported_is_not_a_new_delivery(self):
        tr = StationTrace()
        tr.open()
        tr.extract()
        self.assertEqual(tr.deposit()["deposited_ids"], ["SugarCube1"])
        tr.move("SugarCube1", (.4,0,.018), "Pot", "right")
        self.assertEqual(tr.move("SugarCube1", (.4,0,.018), "Pot")["deposited_ids"], [])
        tr.move("SugarCube1", (.4,0,.088), hand="right")
        self.assertEqual(tr.move("SugarCube1", (.4,0,.018), "Pot")["deposited_ids"], ["SugarCube1"])

    def test_cube_handoff_after_extraction_preserves_identity_and_recipe_at_release(self):
        tr = StationTrace()
        tr.open()
        tr.extract()
        tr.move("SugarCube1", (.4,0,.11), hand="left")
        tr.move("SugarCube1", (.4,0,.10))
        tr.contacts["active_foods"] = ["AppleW1"]
        tr.contacts["contents"]["Pot"].append("AppleW1")
        tr.contacts["support"].append(("AppleW1","Pot"))
        sample = tr.move("SugarCube1", (.4,0,.018), "Pot")
        self.assertEqual(sample["deposited_ids"], ["SugarCube1"])
        self.assertEqual(sample.get("deposit_food_ids"), {"SugarCube1":[]})

    def test_finished_reseat_survives_a_missing_sample_while_seat_is_still_supported(self):
        tr = StationTrace()
        tr.open()
        tr.extract()
        tr.move("SugarLid", (0,.05,.058), hand="left")
        self.assertTrue(tr.move("SugarLid", (0,.05,.056), "SugarJar")["lid_reclosed"])
        hands = tr.contacts["hands"]
        tr.contacts["hands"] = None
        self.assertIsNone(tr.tick())
        tr.contacts["hands"] = hands
        self.assertTrue(tr.tick()["lid_reclosed"])

    def test_missing_grip_sensor_during_inversion_does_not_refill_available_salt(self):
        tr = StationTrace()
        tr.move("SaltShaker", (.4,0,.24), quat=(1,0,0,0))
        hands = tr.contacts["hands"]
        tr.contacts["hands"] = None
        for _ in range(20):
            self.assertIsNone(tr.tick(.5))
        tr.contacts["hands"] = hands
        sample = tr.tick()
        self.assertEqual(sample["remaining_g"], 0.)
        self.assertEqual(sample["pot_step_g"], 0.)

    def test_pinch_requires_opposing_loaded_fingers_of_the_same_hand(self):
        from .suite_plant import ContactSampler
        from types import SimpleNamespace

        sensor = ContactSampler.__new__(ContactSampler)
        sensor.stage_id, sensor.cache, sensor.active, sensor.errors = 1, {}, {}, []
        paths = {1:"/World/KitchenFrame/RobotDock/L1/xarm_left_left_finger/pad",
                 2:"/World/KitchenFrame/RobotDock/L1/xarm_left_right_finger/pad",
                 3:"/World/KitchenFrame/RobotDock/L1/xarm_right_right_finger/pad",
                 4:"/World/KitchenFrame/Items/SugarCube1/Crystal"}
        sensor.decode = paths.__getitem__
        def load(i, normal):
            h = SimpleNamespace(stage_id=1,collider0=i,collider1=4,type="PERSIST",
                                num_contact_data=1,contact_data_offset=0)
            sensor._collect([h], [SimpleNamespace(impulse=(.001,0,0),normal=normal)])
        load(1, (1,0,0))
        load(3, (-1,0,0))
        self.assertEqual(sensor.read()["hands"]["left"], [])
        load(2, (1,0,0))
        self.assertEqual(sensor.read()["hands"]["left"], [])
        load(2, (-1,0,0))
        self.assertEqual(sensor.read()["hands"]["left"], ["SugarCube1"])

    def test_usd_salt_stream_has_visible_points_and_valid_extent(self):
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("OpenUSD Python bindings required")
        from pathlib import Path
        import numpy as np
        assets = Path(__file__).resolve().parents[1] / "assets"
        stage = Usd.Stage.CreateInMemory()
        for name in ("SaltShaker", "SugarJar", "SeasoningTray", "Pot"):
            prim = stage.DefinePrim(seasoning.ITEMS + "/" + name, "Xform")
            asset = "cookware.usda" if name == "Pot" else "seasonings.usda"
            prim.GetReferences().AddReference(str(assets/asset), "/Models/"+name)
        station = seasoning.SeasoningStation.from_stage(stage)
        station.appearance(np.array([.3, .6, .5]), .12, True)
        stream = UsdGeom.Points.Get(stage, "/World/KitchenFrame/DispensedSalt")
        self.assertEqual(stream.GetVisibilityAttr().Get(), UsdGeom.Tokens.inherited)
        points = np.asarray(stream.GetPointsAttr().Get())
        self.assertGreater(len(points), 1)
        lo, hi = np.asarray(stream.GetExtentAttr().Get())
        self.assertTrue(np.all(lo <= points-.00125) and np.all(points+.00125 <= hi))
        station.appearance(np.array([.3, .6, .5]), 0., False)
        self.assertEqual(stream.GetVisibilityAttr().Get(), UsdGeom.Tokens.invisible)

    def test_private_trail_keeps_short_grips_and_every_flow_substep(self):
        import gzip
        import json
        import tempfile
        from pathlib import Path
        from .suite_episode import Episode

        with tempfile.TemporaryDirectory() as td:
            episode = Episode(dict(run_id="test"), "A1", 1, td)
            trail = Path(td) / "physics.jsonl.gz"
            episode.trail = gzip.open(trail, "wt")
            try:
                for i, (held, flow) in enumerate((([],False), (["SugarLid"],False), ([],False),
                                                  (["SaltShaker"],True), (["SaltShaker"],True),
                                                  ([],False))):
                    sample = dict(held_ids=held, flowing=flow)
                    episode.observe(i/120, dict(pear_a=False, apple_b=False), dict(seasoning=sample))
            finally:
                episode.close()
            with gzip.open(trail, "rt") as stream:
                self.assertEqual([json.loads(row)["t"] for row in stream], [i/120 for i in range(6)])

    def test_missing_physics_channels_are_unknown(self):
        tr = StationTrace()
        tr.contacts["hands"] = None
        self.assertIsNone(tr.tick())


if __name__ == "__main__":
    unittest.main()
