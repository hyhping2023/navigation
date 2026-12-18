"""Pure contact-stream regressions; no synthetic stream is a simulation result."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from evidence import ActiveContacts, EvidenceRecorder, candidate_pad
except ImportError:
    ActiveContacts = EvidenceRecorder = candidate_pad = None


class ContactStreamTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(ActiveContacts, "active contact history implementation required")
        self.contacts = ActiveContacts([0, 0, 0], [1, 0, 0], [0, 1, 0])
        self.point = SimpleNamespace(position=(1, 2, 3), normal=(0, 0, 1), impulse=(0, 0, 0.03), separation=-0.0005)
        self.header = lambda kind, a, b, n: SimpleNamespace(
            type=SimpleNamespace(name=kind),
            actor0=a.rsplit("/", 1)[0],
            actor1=b.rsplit("/", 1)[0],
            collider0=a,
            collider1=b,
            contact_data_offset=0,
            num_contact_data=n,
            stage_id=2,
        )
        self.a = "/Props/cup/Body"
        self.b = "/Table/Top"

    def test_positive_gap_is_not_a_touch_in_any_predicate(self):
        from evidence import physical_contact
        self.assertFalse(physical_contact({"separation_m":.002,"impulse":0}))
        self.assertTrue(physical_contact({"separation_m":-.00001,"impulse":0}))
        self.assertTrue(physical_contact({"separation_m":.00001,"impulse":.0004}))
        self.assertTrue(physical_contact({"impulse":0}))

    def test_persistence_loss_and_stage_filter(self):
        header = self.header("CONTACT_FOUND", self.a, self.b, 1)
        self.contacts.ingest([header], [self.point], str, 2)
        first = self.contacts.snapshot()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["impulse"], 0.03)
        self.assertEqual(first[0]["separation_m"], -0.0005)
        self.contacts.ingest([], [], str, 2)
        self.assertEqual(first, self.contacts.snapshot())  # sleeping pair
        header.stage_id = 3
        self.contacts.ingest([header], [], str, 2)
        self.assertEqual(first, self.contacts.snapshot())
        self.contacts.ingest([self.header("CONTACT_LOST", self.b, self.a, 0)], [], str, 2)
        self.assertEqual(self.contacts.snapshot(), [])

    def test_normals_rotate_and_zero_impulse_replaces_old_load(self):
        self.contacts = ActiveContacts([1, 2, 3], [0, 1, 0], [-1, 0, 0])
        p = self.point
        p.normal = (1, 0, 0)
        self.contacts.ingest([self.header("CONTACT_FOUND", self.a, self.b, 1)], [p], str, 2)
        value = self.contacts.snapshot()[0]
        self.assertEqual(value["point"], [0, 0, 0])
        self.assertEqual(value["normal"], [0, -1, 0])
        p.impulse = (0, 0, 0)
        self.contacts.ingest([self.header("CONTACT_PERSIST", self.a, self.b, 1)], [p], str, 2)
        self.assertEqual(self.contacts.snapshot()[0]["impulse"], 0)
        self.contacts.ingest([self.header("CONTACT_PERSIST", self.a, self.b, 0)], [], str, 2)
        self.assertEqual(self.contacts.snapshot(), [])

    def test_physical_frame_records_table_load_and_survives_sleep(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tasks.manifest import instance

        m = instance("U2", "dev", 0)
        rec = EvidenceRecorder(None, m)
        f = m["frame"]
        rec._reported = ["/Props/Plate_A1"]
        vertices = [[-0.01, -0.01, 0], [0.01, -0.01, 0], [0, 0.01, 0.03]]
        links = {}
        for side in ("left", "right"):
            for label in ("palm", "finger1", "finger2"):
                name = f"{side}_{label}"
                rec.hand_geometry[name] = dict(role=f"{side}.{label}", vertices=vertices)
                links[name] = dict(
                    position_m=[2.7, 0.7, 1.15],
                    orientation_xyzw=[0, 0, 0, 1],
                    linear_velocity_m_s=[0, 0, 0],
                    angular_velocity_rad_s=[0, 0, 0],
                )
        objects = {
            k: dict(v, linear_velocity_m_s=[0, 0, 0], angular_velocity_rad_s=[0, 0, 0])
            for k, v in m["objects"].items()
        }
        x, y, z = objects["Plate_A1"]["position_m"]
        self.point.position = tuple(
            f["origin_world_m"][i] + x * f["ex"][i] + y * f["ey"][i] + (0.85 if i == 2 else 0)
            for i in range(3)
        )
        rec.stream.ingest(
            [
                self.header(
                    "CONTACT_FOUND",
                    "/World/KitchenFrame/Props/Plate_A1/BodyHull",
                    "/World/TableA/Asset/Top",
                    1,
                )
            ],
            [self.point],
            str,
            2,
        )
        frame = rec.sample(0, 0, objects, links, 0.0, 0.0)
        self.assertEqual(frame["objects"]["Plate_A1"]["base_supports"], ["TableA"])
        self.assertTrue(rec.capabilities["support_contacts"])
        self.assertFalse(rec.capabilities["pad_patches"])
        frame = rec.sample(1, 1 / 60, objects, links, 0.0, 0.0)
        self.assertEqual(frame["objects"]["Plate_A1"]["base_supports"], ["TableA"])
        self.assertEqual(frame["violations"], [])
        with self.assertRaises(ValueError):
            rec.sample(3, 3 / 60, objects, links, 0.0, 0.0)

    def test_blade_and_table_collision_classification(self):
        from evidence import contact_violations, semantic_path

        self.assertEqual(
            semantic_path("/World/KitchenFrame/Props/Knife_B/Blade", (0.8, 2, 0.9), {}), "Knife_B.blade"
        )
        self.assertEqual(
            semantic_path("/World/TableA/Asset/mesh", (0.6, 0.6, 0.55), {}),
            "fixture.TableA.substructure",
        )
        self.assertEqual(semantic_path("/World/TableA/Asset/mesh", (0.6, 0.6, 0.85), {}), "TableA")
        self.assertTrue(contact_violations([("left.finger1", "right.finger2")]))
        self.assertFalse(
            contact_violations([("right.finger2", "WaterBottle_A"), ("left.finger1", "WaterBottle_A")])
        )


if __name__ == "__main__":
    unittest.main()
