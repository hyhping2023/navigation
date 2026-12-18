import json
import tempfile
import unittest
from pathlib import Path

from kitchen_eval.catalog import load_catalog
from kitchen_eval.suite_episode import Episode, validate_action
from kitchen_eval.suite_report import summarize
from kitchen_eval.model_entry import serve_model


class BenchmarkTests(unittest.TestCase):
    def test_resume_keeps_physics_and_policy_fixed_across_gpu_allocation_changes(self):
        from run_benchmark import same_protocol

        config = dict(
            versions={"runtime/on_gpu.sh": "old", "run_benchmark.py": "old", "observer.py": "A"},
            model_entry="m:act",
            seeds=[11],
            settle_seconds=1,
        )
        recorded = dict(config, run_id="run", fingerprint="old", environment_hash="old", dispatches=[])
        new = dict(
            config,
            versions=dict(config["versions"], **{"runtime/on_gpu.sh": "new", "run_benchmark.py": "new"}),
        )
        self.assertTrue(same_protocol(recorded, new))
        self.assertFalse(same_protocol(recorded, dict(new, model_entry="different:act")))
        self.assertFalse(same_protocol(recorded, dict(new, settle_seconds=0)))
        self.assertFalse(
            same_protocol(recorded, dict(new, versions=dict(new["versions"], **{"observer.py": "B"})))
        )

    def test_action_bounds_and_invalid_outputs(self):
        valid = validate_action({"joints": [0.2], "base_velocity": [0.1, 0, 0]}, [0.0], [[-1, 1]])
        self.assertEqual(valid["joints"], [0.2])
        for bad in (
            {"joints": [True]},
            {"joints": [float("nan")]},
            {"joints": [2.0]},
            {"joints": [0.0, 0.0]},
            {"base_velocity": [0.3, 0.3, 0]},
            {"done": 1},
            {"success": True},
            {},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_action(bad, [0.0], [[-1, 1]])

    def test_callable_report_and_missing_episode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "external.py"
            model.write_text(
                "def act(obs):\n assert obs['reset'] and 'values' not in obs\n return {'done': True}\n"
            )
            import sys

            config = dict(
                protocol="kitchen-control-v1",
                run_id="abc",
                model_name="example",
                timeout=5,
                settle_seconds=1,
                control_hz=5,
                decisions=5,
                seconds=3,
                seeds=[11],
                tasks=["A1", "B1"],
                fingerprint="test",
                reference_tasks=[],
            )
            out = root / "episodes/A1/11"
            with serve_model(str(model) + ":act", sys.executable, root, 10) as url:
                ep = Episode(dict(config, endpoint=url), "A1", 11, out)
                ep.reset(["q"], [0.0], [0.0, 0.0, 0.0], [[-1, 1]])
                ep.observe(0.0, {"pear_a": False, "apple_b": True}, {"support": []})
                self.assertTrue(ep.action(b"image", [0.0], [0.0, 0.0, 0.0])["done"])
                ep.observe(1.0, {"pear_a": False, "apple_b": True}, {"support": []})
                ep.finish("model_done")
                ep.close()
            (root / "run.json").write_text(json.dumps(config))
            report = summarize(root)
            self.assertEqual(report["coverage"]["completed"], 1)
            self.assertEqual(report["coverage"]["pending"], 1)
            self.assertEqual(report["episodes"][0]["final"]["met"], 1)
            self.assertIsNone(report["official_macro_success"])
            manifest = json.loads((out / "manifest.json").read_text())
            obs = json.loads((out / "actions.jsonl").read_text())["observation"]
            self.assertEqual(obs["episode_id"], manifest["model_episode_id"])
            self.assertNotEqual(obs["episode_id"], manifest["episode_id"])
            self.assertTrue({"values", "physics", "task"}.isdisjoint(obs))
            error_path = root / "episodes/B1/11"
            error_path.mkdir(parents=True)
            (error_path / "error.json").write_text(json.dumps({"error": "submission offline"}))
            partial = summarize(root)
            unavailable = next(g for g in partial["tasks"] if g["task"] == "B1")
            self.assertEqual((unavailable["failed"], unavailable["errors"]), (0, 1))
            self.assertIsNone(unavailable["success_rate"])
            trail = out / "physics.jsonl.gz"
            good = trail.read_bytes()
            trail.write_bytes(good[:-4])
            with self.assertRaisesRegex(ValueError, "Evidence hash mismatch"):
                summarize(root)
            trail.write_bytes(good)
            image = next(out.glob("*.jpg"))
            image.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                summarize(root)

    def test_default_catalog_count(self):
        self.assertEqual(len(load_catalog()), 20)

    def test_staged_copy_fingerprints_its_own_calibrated_kitchen_assets(self):
        from unittest.mock import patch
        import run_benchmark
        with tempfile.TemporaryDirectory() as td:
            staged = Path(td) / "kitchen_water_staging"
            staged.symlink_to(run_benchmark.ROOT, target_is_directory=True)
            with patch.object(run_benchmark, "ROOT", staged), patch.object(run_benchmark, "file_sha", return_value="sha"):
                versions = run_benchmark.source_versions()
            self.assertIn("assets/white_mobile_table.usdz", versions)
            self.assertFalse(any(k.startswith("../kitchen_benchmark/") for k in versions))
            self.assertIn("../generated/l1_air/combined/l1_air_combined.usda", versions)

    def test_floor_drop_and_recovery_require_stable_load(self):
        with tempfile.TemporaryDirectory() as td:
            ep = Episode({"run_id": "test"}, "A1", 11, td)
            facts = {
                "support": [["Pear", "/World/Floor/geometry"]],
                "bodies": {"Pear": [0, 0, 0, 0, 0]},
                "touched": [],
            }
            self.assertEqual(ep.drops(0.0, facts), [])
            opened = ep.drops(0.21, facts)
            self.assertEqual(opened[0]["phase"], "open")
            facts["support"] = [["Pear", "TableA"]]
            facts["touched"] = ["Pear"]
            self.assertEqual(ep.drops(0.5, facts), [])
            facts["touched"] = []
            self.assertEqual(ep.drops(0.55, facts), [])
            self.assertEqual(ep.drops(0.8, facts), [{"id": opened[0]["id"], "phase": "recover"}])
