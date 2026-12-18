import unittest
import numpy as np
from scipy.spatial import ConvexHull

from .food_physics import partition, split_names
from .cooking import ThermalClock


class FoodTests(unittest.TestCase):
    def test_partition(self):
        solid = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (0,2)],float)
        wedges = partition(solid)
        self.assertEqual(len(wedges),6)
        self.assertAlmostEqual(sum(w["volume"] for w in wedges), ConvexHull(solid).volume)
        self.assertEqual(len(set(split_names("Apple"))), 6)
        for i,w in enumerate(wedges):
            self.assertGreater(w["volume"],0)
            self.assertAlmostEqual(ConvexHull(w["points"]).volume,w["volume"])

    def test_history_at_cut(self):
        children = split_names("TomatoLeft")
        profiles = {"TomatoLeft":("tomato","whole"),**{n:("tomato","wedge") for n in children}}
        clock = ThermalClock(profiles)
        prior = clock.advance(5,60,True,{"TomatoLeft"},["TomatoLeft"])["items"]["TomatoLeft"]
        self.assertEqual(prior["state"],"warming")
        clock.inherit("TomatoLeft",children)
        next_rows = clock.advance(.1,60,True,{children[0]},children)["items"]
        self.assertEqual(set(next_rows),set(children))
        self.assertEqual(next_rows[children[1]]["state"],"warming")
        self.assertAlmostEqual(next_rows[children[0]]["dose_s"],5.1)
        self.assertAlmostEqual(next_rows[children[1]]["dose_s"],5.)
