import copy
import json
import unittest

from .catalog import PACKAGE, ROOT, load_catalog
from .dashboard import build_data
from .scoring import evaluate


class KitchenEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_catalog()
        cls.examples = {e["id"]: e for e in json.loads(
            (PACKAGE / "examples/scoring_traces.json").read_text(encoding="utf-8"))}

    def run_example(self, key):
        e = self.examples[key]
        return evaluate(self.tasks[e["task"]], e)

    def test_catalog_and_built_page(self):
        self.assertEqual(len(self.tasks), 20)
        self.assertEqual(sum(t["role"] == "诊断" for t in self.tasks.values()), 8)
        self.assertEqual((ROOT / "dashboard/data.js").read_text(encoding="utf-8"), build_data())

    def test_processing_coverage(self):
        needed = {code: set(task.get("requires", [])) for code, task in self.tasks.items()}
        cutting = {code for code, flags in needed.items() if "切块" in flags}
        cooking = {code for code, flags in needed.items() if "烹饪" in flags}
        self.assertEqual(cutting, {"A2", "A3", "A4", "B3", "C3", "D3", "D4", "E2", "E4"})
        self.assertEqual(cooking, {"B4", "D1", "D3", "D4", "E2", "E4"})
        self.assertEqual(len(cutting | cooking), 11)
        self.assertEqual({code for code, flags in needed.items() if "撒盐" in flags}, {"D1", "D4"})
        self.assertEqual({code for code, flags in needed.items() if "取冰糖" in flags}, {"D3"})

    def test_actual_split_and_portion_recovery(self):
        self.assertTrue(self.run_example("press")["final"]["success"])
        self.assertEqual(self.run_example("touch-only")["final"]["met"], 0)
        misplaced, corrected = self.run_example("rebalance")["timeline"][-2:]
        self.assertEqual((misplaced["met"], corrected["met"]), (2, 4))
        self.assertEqual((corrected["incidents"], corrected["recovered"]), (1, 1))
        self.assertTrue(corrected["success"])

    def test_early_addition_preserves_dish_credit(self):
        self.assertTrue(self.run_example("staged")["final"]["success"])
        final = self.run_example("early-add")["final"]
        self.assertEqual((final["met"], final["total"]), (10, 11))
        self.assertEqual({k for k, v in final["states"].items() if not v}, {"add"})
        self.assertFalse(final["success"])

    def test_salt_required_even_if_cooking_succeeds(self):
        stages = [
            (), ("cut_t",), ("salt_lift",), ("salt_pour",), ("soft",),
            ("salt_return", "off", "carry"), ("salt_return", "off", "served", "fridge"),
        ]
        d4_frames = [
            dict(t=i, values={rule["id"]: rule["id"] in stage for rule in self.tasks["D4"]["criteria"]})
            for i, stage in enumerate(stages)
        ]
        for task_id, frames in (("D1", self.examples["salt-retry"]["frames"]), ("D4", d4_frames)):
            task = self.tasks[task_id]
            self.assertTrue(evaluate(task, dict(task=task_id, ended=True, frames=frames))["final"]["success"])
            for omitted in ("salt_lift", "salt_pour", "salt_return"):
                with self.subTest(task=task_id, omitted=omitted):
                    episode = dict(task=task_id, ended=True, frames=copy.deepcopy(frames))
                    for frame in episode["frames"]:
                        frame["values"][omitted] = False
                    final = evaluate(task, episode)["final"]
                    self.assertIs(final["success"], False)
                    self.assertIs(final["states"][omitted], False)
                    self.assertTrue(final["states"]["off"])
                    if task_id == "D4" and omitted != "salt_return":
                        self.assertFalse(final["states"]["carry"])

    def test_sugar_steps_have_individual_credit(self):
        example = self.examples["staged"]
        for omitted, blocked in (
            ("jar_open", {"jar_open", "sugar_pick", "sugar_pot", "jar_closed"}),
            ("sugar_pick", {"sugar_pick", "sugar_pot", "jar_closed"}),
            ("sugar_pot", {"sugar_pot"}),
            ("jar_closed", {"jar_closed"}),
        ):
            with self.subTest(omitted=omitted):
                episode = copy.deepcopy(example)
                for frame in episode["frames"]:
                    frame["values"][omitted] = False
                final = evaluate(self.tasks["D3"], episode)["final"]
                self.assertEqual({k for k, v in final["states"].items() if v is False}, blocked)
                self.assertFalse(final["success"])
                self.assertTrue(final["states"]["dish"])

    def test_parallel_dishes_and_thermal_evidence(self):
        for name in ("two-course", "cook-first"):
            self.assertTrue(self.run_example(name)["final"]["success"])
        under = self.run_example("undercooked")["final"]
        self.assertFalse(under["states"]["hot_bowl"])
        self.assertEqual((under["met"], under["total"], under["success"]), (7, 8, False))
        unknown = self.run_example("unknown-heat")["final"]
        self.assertIsNone(unknown["success"])
        self.assertIsNone(unknown["states"]["hot_bowl"])

    def test_cooking_requires_heat_before_service_and_shutdown(self):
        episode = copy.deepcopy(self.examples["two-course"])
        for f in episode["frames"]:
            f["values"]["heat_t"] = False
        final = evaluate(self.tasks["E4"], episode)["final"]
        self.assertFalse(final["states"]["hot_bowl"])
        self.assertFalse(final["states"]["off"])
        self.assertTrue(final["states"]["cold_plate"])

    def test_two_valid_orders(self):
        for key in ("serve", "reorder"):
            with self.subTest(key=key):
                result = self.run_example(key)
                self.assertIs(result["final"]["success"], True)
                self.assertIsNone(result["timeline"][0]["success"])
                self.assertFalse(result["timeline"][0]["states"]["close"])

    def test_slip_and_recovery(self):
        steps = self.run_example("recover")["timeline"]
        self.assertEqual([s["met"] for s in steps], [0, 1, 2, 3, 2, 3, 4])
        self.assertEqual((steps[-1]["incidents"], steps[-1]["recovered"]), (1, 1))
        self.assertIs(steps[-1]["success"], True)

    def test_partial_and_process_requirement(self):
        self.assertEqual(self.run_example("open-door")["final"]["progress"], .75)
        shortcut = self.run_example("shortcut")["final"]
        self.assertIs(shortcut["success"], False)
        self.assertEqual(shortcut["progress"], .6)
        self.assertTrue(self.run_example("transport")["final"]["success"])

    def test_out_of_order_and_repeated_events(self):
        e = copy.deepcopy(self.examples["transport"])
        e["frames"][2]["values"]["unload"] = True
        e["frames"][3]["values"]["unload"] = False
        e["frames"][3]["values"]["carry"] = True
        end = evaluate(self.tasks["E3"], e)["final"]
        self.assertTrue(end["states"]["carry"])
        self.assertFalse(end["states"]["unload"])

    def test_missing_evidence_can_resolve(self):
        e = copy.deepcopy(self.examples["unknown"])
        self.assertIsNone(evaluate(self.tasks["E3"], e)["final"]["progress"])
        e["frames"][2]["values"]["carry"] = True
        e["frames"][3]["values"]["unload"] = True
        self.assertTrue(evaluate(self.tasks["E3"], e)["final"]["success"])

    def test_reject_invalid_inputs(self):
        for problem in ("missing", "time", "value", "recovery"):
            with self.subTest(problem=problem):
                e = copy.deepcopy(self.examples["serve"])
                f = e["frames"][1]
                if problem == "missing":
                    del f["values"]["take"]
                elif problem == "time":
                    f["t"] = 0
                elif problem == "value":
                    f["values"]["take"] = 1
                else:
                    f["incidents"] = [{"id": "unknown", "phase": "recover"}]
                with self.assertRaises(ValueError):
                    evaluate(self.tasks["E1"], e)

    def test_unfinished_episode(self):
        e = dict(self.examples["serve"], ended=False)
        self.assertIsNone(evaluate(self.tasks["E1"], e)["final"]["success"])
