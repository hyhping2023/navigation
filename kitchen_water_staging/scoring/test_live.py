import math
import unittest
from . import live

P = "/World/KitchenFrame/Props/WaterBottle_A/Body"
T = "/World/KitchenFrame/KitchenCorner/Workstations/TableA/top"


def state(xyz):
    return dict(xyz=xyz, quat_xyzw=[0, 0, 0, 1], lin=[0, 0, 0], ang=[0, 0, 0])


def sample():
    st = {"WaterBottle_A": state([1.0, 0.5, 1.0])}
    hands = {}
    for side in ("left", "right"):
        for i, label in enumerate(("palm", "finger1", "finger2")):
            name = f"xarm_{side}_{label}"
            st[name] = state([1, 0.5, 1])
            hands[name] = dict(
                role=f"{side}.{label}", vertices=[[0, 0, 0], [0.02, 0, 0], [0, 0.03, 0], [0, 0, 0.04]]
            )
            if i:
                hands[name]["pad"] = dict(
                    center=[0, 0, 0], normal=[0, 1, 0], u=[1, 0, 0], half=[0.02, 0.025], tolerance=0.003
                )
    pair = dict(a=P, b=T, point=[1, 0.5, 0.85], normal=[0.0, 0.0, 1.0], impulse=0.1)
    return st, hands, pair


class MeasuredFrameTests(unittest.TestCase):
    def test_normal_convention_keyed_to_contact_side_and_real_base(self):
        states, hg, pair = sample()
        for flip in (False, True):
            c = dict(pair)
            if flip:
                c.update(a=T, b=P, normal=[0, 0, -1])
            f = live.make_frame(
                8, states, [c], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
            )
            b = f["objects"]["WaterBottle_A"]
            self.assertEqual(b["base_supports"], ["TableA"])
            self.assertEqual(b["supports"], ["TableA"])
            self.assertAlmostEqual(min(p[2] for p in b["base"]), 0.85)
            self.assertAlmostEqual(max(p[2] for p in b["vertices"]), 1.15)

    def test_pad_face_vs_outer_finger(self):
        st, hg, pair = sample()
        pair.update(b="/World/Dock/xarm_left_finger1/shape", point=[1, 0.5, 1], normal=[0, 1, 0])
        f = live.make_frame(
            0, st, [pair], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
        )
        self.assertEqual(f["contacts"][0]["b"], "left.pad1")
        pair["point"] = [1, 0.512, 1]
        f = live.make_frame(
            0, st, [pair], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
        )
        self.assertEqual(f["contacts"][0]["b"], "left.finger1")

    def test_twist_includes_rotation_and_compensates_velocity_reference(self):
        st, hg, pair = sample()
        st["WaterBottle_A"]["ang"] = [0, 0, 1]
        f = live.make_frame(
            0, st, [], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
        )
        self.assertGreater(f["objects"]["WaterBottle_A"]["relative_speed"]["left"], 0.030)
        st["xarm_left_palm"]["ang"] = [0, 0, 1]
        st["xarm_left_palm"].update(com_xyz=[1, 0.52, 1], lin=[-0.02, 0, 0])
        f = live.make_frame(
            0, st, [], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
        )
        self.assertAlmostEqual(f["objects"]["WaterBottle_A"]["relative_speed"]["left"], 0.0)

    def test_missing_hand_shape_or_invalid_normal_is_rejected(self):
        st, hg, pair = sample()
        del hg["xarm_right_finger1"]
        with self.assertRaises(ValueError):
            live.make_frame(
                0, st, [pair], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
            )
        st, hg, pair = sample()
        pair["normal"] = [0, 0, 0]
        with self.assertRaises(ValueError):
            live.make_frame(
                0, st, [pair], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
            )


class PerContactOverrideTests(unittest.TestCase):
    def test_same_mesh_contact_can_be_classified_as_table_leg(self):
        st, hg, c = sample()
        c["b_id"] = "fixture.table_a_leg"
        f = live.make_frame(
            0, st, [c], None, {"objects": {"WaterBottle_A": {}}}, hand_geometry=hg, violations=[]
        )
        self.assertEqual(f["objects"]["WaterBottle_A"]["supports"], ["fixture.table_a_leg"])
