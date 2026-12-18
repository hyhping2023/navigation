import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import cooking
from . import water


POT = [0, 0, 0, 0, 0, 0, 1]
FLOOR = "/World/KitchenFrame/Items/Pot/Colliders/Floor"


def source(tilt=-90, x=.094, z=.23):
    return [x, 0, z, *Rotation.from_euler("y", tilt, degrees=True).as_quat()]


def floor(point, distance):
    return FLOOR, point[2] - .00461


class WaterTests(unittest.TestCase):
    def test_fixture_keeps_prior_receipt_until_all_checks_pass(self):
        from . import water_fixture
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)/"water_fixture.json"
            out.write_text('{"passed":true,"version":1}')
            def retry(progress):
                self.assertNotEqual(progress, out)
                self.assertTrue(progress.exists())
                self.assertEqual(json.loads(out.read_text())["version"], 1)
                return {"completed": True, "passed": False}
            with patch.object(water_fixture, "run", retry):
                self.assertFalse(water_fixture.publish_fixture(out)["passed"])
            self.assertEqual(json.loads(out.read_text())["version"], 1)
            passed = {"completed": True, "passed": True, "version": 2}
            with patch.object(water_fixture, "run", return_value=passed):
                water_fixture.publish_fixture(out)
            self.assertEqual(json.loads(out.read_text()), passed)

    def test_flared_profile_upright_volume_and_inverse_level(self):
        import math
        profile = water.BowlProfile([.01,.03,.055],[.020,.040,.050])
        v1 = math.pi*.02*(.02**2 + .02*.04 + .04**2)/3 * 1e6
        v2 = math.pi*.025*(.04**2 + .04*.05 + .05**2)/3 * 1e6
        self.assertAlmostEqual(profile.volume_ml(.03),v1)
        self.assertAlmostEqual(profile.volume_ml(.055),v1+v2)
        self.assertAlmostEqual(profile.level_m(v1),.03)
        self.assertAlmostEqual(profile.level_m(v1+v2),.055)
        self.assertGreater(profile.level_m((v1+v2)/2),(.055+.01)/2)
        self.assertAlmostEqual(profile.retained_ml(1.),v1+v2)
        self.assertLess(profile.retained_ml(.7),v1+v2)
        self.assertEqual(profile.retained_ml(0.),0.)

    def test_visible_surface_stays_horizontal_inside_the_tipped_bowl(self):
        profile = water.WaterTransfer().profile
        for angle in (0.,23.,65.,90.,135.,180.):
            rot = Rotation.from_euler("y",angle,degrees=True)
            vertical = rot.as_matrix()[2]
            points = profile.surface_polygon(vertical,125.)
            self.assertGreater(len(points),3)
            self.assertLess(np.ptp(rot.apply(points)[:,2]),1e-7)
            self.assertTrue(np.all(np.linalg.norm(points[:,:2],axis=1) <=
                                   np.interp(points[:,2],profile.z,profile.r)+1e-7))

    def test_pour_leaves_lowest_bowl_rim_from_every_azimuth(self):
        for angle in (0.,61.,90.,180.,241.,270.):
            w = water.WaterTransfer()
            yaw = Rotation.from_euler("z",angle,degrees=True)
            rotation = yaw*Rotation.from_euler("x",90.,degrees=True)*yaw.inv()
            pos = np.r_[0.,0.,.28]
            row = w.step(.3,[*pos,*rotation.as_quat()],POT,floor)
            exit_local = rotation.inv().apply(np.asarray(row["outlet_xyz"])-pos)
            self.assertAlmostEqual(exit_local[2],w.profile.rim_z)
            np.testing.assert_allclose(exit_local[:2], yaw.apply([0.,-w.outside_rim,0.])[:2],atol=1e-9)
            self.assertAlmostEqual(row["outlet_xyz"][2],pos[2]-w.outside_rim)
            self.assertEqual(row["source_body"],"WaterBowl")
            self.assertGreater(row["pot_ml"],0.)
            self.assertNotIn("cup_ml",row)

    def test_exactly_inverted_bowl_shares_flow_around_the_horizontal_rim(self):
        readings=[]
        for yaw in (0.,45.,123.,180.):
            w = water.WaterTransfer()
            rot=Rotation.from_euler("zy",[yaw,180.],degrees=True)
            pose = [.04,0.,.24,*rot.as_quat()]
            row = w.step(3.,pose,POT,floor)
            self.assertGreater(row["pot_ml"],0.)
            self.assertGreater(row["spilled_ml"],0.)
            self.assertAlmostEqual(row["pot_ml"]+row["spilled_ml"],200.)
            readings.append(row["pot_ml"])
        np.testing.assert_allclose(readings,readings[0])

    def test_gravity_stream_must_cross_the_open_mouth_and_reach_an_interior(self):
        for bowl, pot, hit in (
            (source(x=.24), POT, floor), (source(z=.07), POT, floor),
            (source(), source(90, 0, 0), floor),
            (source(), POT, lambda *_: ("/World/Table", .03)),
            (source(), POT, lambda *_: (FLOOR, .001)),
        ):
            w = water.WaterTransfer()
            r = w.step(.4, bowl, pot, hit)
            self.assertGreater(r["spilled_ml"], 0)
            self.assertEqual(r["pot_ml"], 0)
            self.assertAlmostEqual(r["spilled_ml"] + r["bowl_ml"], 200.)
        upright = water.WaterTransfer().step(10., source(0), POT, floor)
        self.assertEqual((upright["attempts"], upright["bowl_ml"]), (0, 200.))

    def test_short_then_top_up_and_tipped_pot_conserve_water(self):
        w = water.WaterTransfer()
        r = w.step(.4, source(), POT, floor)
        self.assertGreater(r["pot_ml"], 0)
        self.assertFalse(r["water_ready"])
        self.assertIsNone(r["first_attempt_success"])
        w.step(.05, source(0), POT, floor)
        self.assertEqual(w.step(.1, source(), POT, floor)["attempts"], 1)
        self.assertFalse(w.step(.25, source(0), POT, floor)["first_attempt_success"])
        r = w.step(2., source(), POT, floor)
        self.assertTrue(r["water_ready"])
        self.assertTrue(r["recovered"])
        self.assertEqual(r["attempts"], 2)
        self.assertGreater(r["wet_dt_s"], 0)
        self.assertLess(r["wet_dt_s"], 2.)
        r = w.step(.3, source(0), source(110, 0, 0), floor)
        self.assertFalse(r["water_ready"])
        self.assertAlmostEqual(r["pot_ml"] + r["bowl_ml"] + r["spilled_ml"], 200.)

    def test_tiny_drip_ignored_and_one_missed_attempt_can_recover(self):
        w = water.WaterTransfer()
        w.step(.001, source(x=.4), POT, floor)
        self.assertEqual(w.step(.25, source(0), POT, floor)["attempts"], 0)
        w.step(.2, source(x=.4), POT, floor)
        self.assertIs(w.step(.25, source(0), POT, floor)["first_attempt_success"], False)
        r = w.step(4., source(), POT, floor)
        self.assertEqual(r["attempts"], 2)
        self.assertTrue(r["recovered"])
        self.assertGreater(r["spilled_ml"], 0)
        self.assertEqual(r["bowl_ml"], 0.)

    def test_success_invariant_at_60_and_120_hz(self):
        for hz in (60, 120):
            w = water.WaterTransfer()
            wet = 0.
            for _ in range(hz * 3):
                r = w.step(1/hz, source(), POT, floor)
                wet += r["wet_dt_s"]
            self.assertEqual(r["attempts"], 1)
            self.assertTrue(r["first_attempt_success"])
            self.assertFalse(r["recovered"])
            self.assertAlmostEqual(r["pot_ml"], 200.)
            self.assertAlmostEqual(wet, 3. - 80./water.FLOW_ML_S)

    def test_fractional_ml_top_up_reaches_target_and_counts_once(self):
        w = water.WaterTransfer()
        for _ in range(106):
            r = w.step(1/120, source(), POT, floor)
        self.assertAlmostEqual(r["pot_ml"], 79.5)
        for _ in range(24):
            r = w.step(1/120, source(0), POT, floor)
        self.assertIs(r["first_attempt_success"],False)
        for _ in range(4):
            r = w.step(1/120, source(), POT, floor)
            self.assertTrue(r["water_ready"])
            self.assertTrue(r["recovered"])
            self.assertEqual(r["attempts"],2)

    def test_rounding_at_tipped_pot_capacity_needs_no_inflow(self):
        w = water.WaterTransfer()
        w.step(2., source(), POT, floor)
        almost_boundary = [0.,0.,0.,*Rotation.from_euler("y",.8023154275350538).as_quat()]
        r = w.step(1/120, source(0), almost_boundary, floor)
        self.assertTrue(r["water_ready"])
        self.assertEqual(r["wet_dt_s"],1/120)
        self.assertEqual(r["pot_step_ml"],0.)
        self.assertAlmostEqual(r["bowl_ml"]+r["pot_ml"]+r["spilled_ml"],200.)

    def test_partial_sensor_stream_is_unknown_after_a_gap(self):
        w = water.WaterTransfer()
        self.assertIsNone(w.step(.1, None, POT, floor)["water_ready"])
        self.assertIsNone(w.step(4., source(), POT, floor)["first_attempt_success"])
        self.assertIsNone(w.step(.25, source(0), POT, floor)["pot_ml"])
        self.assertIsNone(water.WaterTransfer().step(.1, source(), POT, None)["spilled_ml"])

    def test_source_rim_self_hit_does_not_mask_first_external_receiver(self):
        class LipAtOutlet:
            def raycast_closest(self, origin, direction, distance):
                if origin[2] > .229:
                    return {"hit": True, "collision": water.BOWL+"/RimWall12", "distance": 0.}
                return {"hit": True, "collision": FLOOR, "distance": origin[2]-.00461}
        live = object.__new__(water.LiveWater)
        live.query = LipAtOutlet()
        hit, distance = live.ray(np.array([.0,.0,.23]),3.)
        self.assertEqual(hit, FLOOR)
        self.assertAlmostEqual(distance, .22539)

    def test_invalid_pose_leaves_future_transfer_amounts_unknown(self):
        for bad in (POT[:4], [0, 0, 0, 0, 0, 0, 0], [float("nan"), *POT[1:]]):
            w = water.WaterTransfer()
            self.assertIsNone(w.step(.1, bad, POT, floor)["pot_ml"])
            self.assertIsNone(w.step(1., source(), POT, floor)["water_ready"])

    def test_water_only_gates_protocols_requiring_wet_heat(self):
        profiles = {"food": ("tomato", "whole")}
        dry = cooking.ThermalClock(profiles)
        wet = cooking.ThermalClock(profiles, water_required=True)
        for clock, expected in ((dry, 10.), (wet, 0.)):
            r = clock.advance(10., 60., True, {"food"}, wet_dt_s=0.)
            self.assertEqual(r["items"]["food"]["dose_s"], expected)
            self.assertEqual(r["water_required"], clock is wet)
        r = wet.advance(.1, 60., True, {"food"}, wet_dt_s=.025)
        self.assertAlmostEqual(r["items"]["food"]["dose_s"], .025)
        self.assertTrue(r["items"]["food"]["heating"])
        r = wet.advance(60., 60., True, {"food"}, wet_dt_s=None)
        self.assertAlmostEqual(r["items"]["food"]["dose_s"], .025)
        self.assertFalse(r["items"]["food"]["heating"])
        self.assertFalse(wet.history_known)
        wet.advance(.25, 60., True, {"food"}, wet_dt_s=.25)
        self.assertFalse(wet.history_known)
