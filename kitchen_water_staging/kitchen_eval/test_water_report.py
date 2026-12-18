import unittest

from .catalog import load_catalog
from . import suite_report
from .test_audit_food import sample
from .audit_food import food_evidence


class WaterReportTests(unittest.TestCase):
    def test_partial_telemetry_is_missing_but_unattempted_full_cup_is_known(self):
        state = dict(cup_ml=200., pot_ml=0., spilled_ml=0., attempts=0,
                     first_attempt_success=None, recovered=False)
        self.assertEqual(suite_report.terminal_water(state), state)
        self.assertIsNone(suite_report.terminal_water(dict.fromkeys(state)))
        self.assertIsNone(suite_report.terminal_water(dict(state, pot_ml=None)))

    def test_attempt_and_recovery_denominators_exclude_missing_or_unfinished_pours(self):
        def episode(attempts, first, recovered, success):
            return {"state": "completed", "water": {"attempts": attempts,
                    "first_attempt_success": first, "recovered": recovered},
                    "final": {"success": success}}

        rows = [episode(0, None, False, False), episode(1, None, False, False),
                episode(1, True, False, True), episode(2, False, True, True),
                episode(2, False, False, False), {"state": "completed", "water": None},
                {"state": "pending"}]
        result = suite_report.water_metrics(rows)
        self.assertEqual((result["available"], result["missing"], result["no_attempt"],
                          result["unresolved_first"]), (5, 1, 1, 1))
        self.assertEqual(result["first_success_rate"], 1 / 3)
        self.assertEqual(result["recovery_rate"], 0.5)
        self.assertEqual(result["recovered_and_success"], 1)
        self.assertIsNone(suite_report.water_metrics(rows[:2])["recovery_rate"])

    def test_audit_respects_wet_heat_and_reports_unobserved_water(self):
        row = sample(0)
        facts = row["facts"]
        facts["thermal"].update(stove_on=True, water_required=True)
        facts["thermal"]["items"]["Pear"].update(in_pot=True)
        facts["water"] = {"water_ready": False}
        self.assertEqual(food_evidence([row], 0)["issues"], [])
        facts["thermal"]["items"]["Pear"]["heating"] = True
        self.assertTrue(food_evidence([row], 0)["issues"])
        del facts["water"]
        self.assertTrue(any("water" in v for v in food_evidence([row], 0)["gaps"]))

    def test_current_report_renders_dry_and_recovery_examples_and_measured_volumes(self):
        from .dashboard import scored_examples
        from .task_report import build_task_report
        examples = {x["id"]: x for x in scored_examples(load_catalog())}
        retry = examples["water-retry"]["frames"]
        self.assertTrue(retry[-1]["success"])
        for frame in retry:
            water = frame["water"]
            self.assertAlmostEqual(sum(water[k] for k in ("cup_ml", "pot_ml", "spilled_ml")), 200)
        html = build_task_report()
        self.assertIn('value="water-retry"', html)
        self.assertIn('id="water-readout"', html)

