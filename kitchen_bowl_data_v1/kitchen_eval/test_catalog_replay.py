import hashlib
import json
import unittest

from .catalog import load_catalog, recorded_catalog


class CatalogReplayTests(unittest.TestCase):
    def test_pre_seasoning_run_keeps_its_cooking_instructions_and_scores(self):
        cfg = {"versions": {
            "kitchen_eval/criteria.json": "a8bb699fb988180fca4bf7e715700f201ecd8d783cfebfc70d53cbd88021a4f5",
            "TASK_SCENARIOS.md": "6cd8b110a0a8efe99f2c2eb3ea54d5dd969803e6d570f80f9c4bf1739fe6637d",
        }}
        old = recorded_catalog(cfg)
        self.assertEqual([r["id"] for r in old["D1"]["criteria"]], ["heat", "soft_pot", "off", "stock"])
        self.assertNotIn("冰糖", old["D3"]["instruction"])
        self.assertNotIn("盐", old["D4"]["instruction"])

    def test_water_bowl_protocol_keeps_dining_and_all_other_tasks(self):
        cup = recorded_catalog({"versions": {
            "kitchen_eval/criteria.json": "03b6a9b32e61d5d3106e4a6dea7117fe12c4bba03dbaa68e80fb5a2c0d94212f",
            "TASK_SCENARIOS.md": "39a8909fe0e17566fa9beea1e328df0c9915317b0322f51f278931a00f2f7723",
        }})
        live = load_catalog()
        self.assertEqual({k for k in live if live[k] != cup[k]}, {"D1", "D3"})
        for k in ("D1", "D3"):
            self.assertIn("炉旁的大水碗", live[k]["instruction"])
            self.assertIn("量杯", cup[k]["instruction"])
            water = next(r for r in live[k]["criteria"] if r["id"] == "water")
            self.assertEqual(water["source_body"], "WaterBowl")

    def test_archived_catalog_fingerprints_preserve_all_recorded_tasks(self):
        for criteria_sha, instructions_sha, catalog_sha in (
            ("03b6a9b32e61d5d3106e4a6dea7117fe12c4bba03dbaa68e80fb5a2c0d94212f",
             "39a8909fe0e17566fa9beea1e328df0c9915317b0322f51f278931a00f2f7723",
             "0c5f9be32c9ce2d1444c6983a4248796b19c012ee4858f0eac7ecd0e86fd9da2"),
            ("3e635f2265c2c77395bd80728dcdbadfe00461379db2641d33a23686e1d347da",
             "33a164713b1cf8841473df18d28ce1f7e45234ed20881f6b1fd2ad9480ac06c7",
             "f0e912af5ee392b1e5a5397936f81e2b12c25aaccc4909ca23b4d321c77f7052"),
            ("01236036284668db564224b88449c2714724f88b546a766213726a004ca9a283",
             "6efc49d4c67d967b5df5dc3af4953fc927d29db1a2d974c37b7dc1aadf69ca77",
             "fd05b604ca5724fc91389f7de8f23052f8e6843ba61fcdef8b65627d610faa09"),
            ("a8bb699fb988180fca4bf7e715700f201ecd8d783cfebfc70d53cbd88021a4f5",
             "4493fda7dc2512861e08f47819e880a24ff9b366838d08290fabd3dd0de9ff92",
             "48a27a19c7e5ab544704d5495a05a225272aea7f5cc997b6ca86a3dc6491ea95"),
            ("a8bb699fb988180fca4bf7e715700f201ecd8d783cfebfc70d53cbd88021a4f5",
             "6cd8b110a0a8efe99f2c2eb3ea54d5dd969803e6d570f80f9c4bf1739fe6637d",
             "48a27a19c7e5ab544704d5495a05a225272aea7f5cc997b6ca86a3dc6491ea95"),
        ):
            with self.subTest(criteria=criteria_sha):
                old = recorded_catalog({"versions": {"kitchen_eval/criteria.json": criteria_sha,
                                                     "TASK_SCENARIOS.md": instructions_sha}})
                data = json.dumps(old, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
                self.assertEqual(hashlib.sha256(data).hexdigest(), catalog_sha)

    def test_snapshot_precedes_installed_catalog(self):
        saved = load_catalog()
        saved["D1"]["instruction"] = "归档指令"
        self.assertEqual(recorded_catalog({"task_catalog": saved})["D1"]["instruction"], "归档指令")

    def test_unrecognized_old_hash_cannot_be_regraded(self):
        with self.assertRaisesRegex(ValueError, "catalog"):
            recorded_catalog({"versions": {"kitchen_eval/criteria.json": "unknown", "TASK_SCENARIOS.md": "unknown"}})
