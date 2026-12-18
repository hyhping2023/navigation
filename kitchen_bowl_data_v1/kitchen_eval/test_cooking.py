import unittest

from . import cooking


class CookingTests(unittest.TestCase):
    def test_switch_hysteresis_and_interrupted_dose(self):
        clock = cooking.ThermalClock({"left": ("tomato", "whole"), "right": ("tomato", "whole")})
        def step(dt, knob, support=True, items=("left",)):
            return clock.advance(dt, knob, support, set(items))
        self.assertFalse(step(1, 20)["stove_on"])
        self.assertEqual(step(1, 60, False)["items"]["left"]["dose_s"], 0)
        self.assertEqual(step(1, 60, items=())["items"]["left"]["dose_s"], 0)
        self.assertTrue(step(2, 25)["items"]["left"]["heating"])
        off = step(4, 0)
        self.assertTrue(off["off_after_heat"])
        self.assertEqual(off["items"]["left"]["dose_s"], 2)
        soft = step(7, 65)
        self.assertFalse(soft["off_after_heat"])
        self.assertEqual(soft["items"]["left"]["state"], "soft")
        self.assertEqual(soft["items"]["right"]["state"], "raw")
        self.assertEqual(step(100, 65)["items"]["left"]["state"], "overdone")
        self.assertEqual(step(300, 0)["items"]["left"]["state"], "overdone")

    def test_thresholds_independent_of_step_size(self):
        for hz in (60, 120):
            clock = cooking.ThermalClock({"w": ("tomato", "wedge")})
            for _ in range(4 * hz):
                sample = clock.advance(1 / hz, 60, True, {"w"})
            self.assertEqual(sample["items"]["w"]["state"], "soft")
            self.assertAlmostEqual(sample["items"]["w"]["dose_s"], 4)
