import unittest

from .pilot_evidence import Observer, TOMATOES


class PhysicalObserverTests(unittest.TestCase):
    def setUp(self):
        self.left,self.right=TOMATOES
        self.units={self.left:[1.893,.985,.895,0.,0.],self.right:[2.027,.985,.895,0.,0.],
                    "BowlSmall":[1.565,.932,.779,0.,0.],"BowlLarge":[1.565,.932,.758,0.,0.],
                    "WashBasin":[1.565,.932,.753,0.,0.]}
        self.support={(self.left,"Shelf"),(self.right,"Shelf"),("BowlLarge","WashBasin")}
    def test_only_front_aperture_and_close_after_exit(self):
        obs=Observer("C1")
        def frame(t,angle):
            return obs.sample(t,self.units,self.support,set(),angle)
        frame(0,0)
        self.assertFalse(frame(.21,0)["close"])
        self.units[self.left][1]=1.12
        self.assertFalse(frame(.22,0)["take"])
        self.units[self.left][1]=.985
        frame(.23,40)
        self.units[self.left][1]=1.12
        self.assertTrue(frame(.24,40)["take"])
        self.support.remove((self.left,"Shelf"))
        self.support.add((self.left,"TableA"))
        frame(.25,2)
        good=frame(.46,0)
        self.assertTrue(all(good[n] for n in ("serve","close","other_shelf")))
        self.assertFalse(frame(.47,15)["close"])
    def test_bowl_support_release_and_stability(self):
        obs=Observer("B1")
        self.support.add(("BowlSmall","TableA"))
        obs.sample(0,self.units,self.support,set(),0)
        self.assertTrue(obs.sample(.21,self.units,self.support,set(),0)["small_a"])
        self.assertFalse(obs.sample(.22,self.units,self.support,{"BowlSmall"},0)["small_a"])
        self.units["BowlLarge"][0]+=1
        self.assertFalse(obs.sample(.23,self.units,self.support,set(),0)["large_basin"])
    def test_unavailable_thermal_signal_is_unknown(self):
        obs=Observer("D1")
        val=obs.sample(0,self.units,self.support,set(),0)
        self.assertIsNone(val["heat"])
        self.assertIsNone(val["soft_pot"])
