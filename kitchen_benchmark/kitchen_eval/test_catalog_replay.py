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

    def test_snapshot_precedes_installed_catalog(self):
        saved = load_catalog()
        saved["D1"]["instruction"] = "归档指令"
        self.assertEqual(recorded_catalog({"task_catalog": saved})["D1"]["instruction"], "归档指令")

    def test_unrecognized_old_hash_cannot_be_regraded(self):
        with self.assertRaisesRegex(ValueError, "catalog"):
            recorded_catalog({"versions": {"kitchen_eval/criteria.json": "unknown", "TASK_SCENARIOS.md": "unknown"}})
