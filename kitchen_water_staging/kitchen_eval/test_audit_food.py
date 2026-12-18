import unittest

from . import audit_food
from .catalog import load_catalog
from .cooking import FOODS
from .test_suite_evidence import cut_event


def sample(t, names=FOODS, events=()):
    facts = {
        "cuts": list(events), "active_foods": list(names),
        "bodies": dict.fromkeys(names, [0] * 5), "support": [], "contents": {},
        "target_tomato": "TomatoRight",
        "thermal": {"stove_on": False, "pot_supported": True, "off_after_heat": False,
                    "items": {n: {"state": "raw", "heating": False, "dose_s": 0.,
                                  "in_pot": False} for n in names}},
    }
    return {"t": t, "facts": facts}


class FoodAuditTests(unittest.TestCase):
    def test_missing_channels_never_become_measured_zero(self):
        row = sample(0)
        row["facts"].update(cuts=None, thermal=None)
        missing = audit_food.food_evidence([row], 0)
        self.assertIsNone(missing["split_fruits"])
        self.assertIsNone(missing["max_dose_s"])
        self.assertTrue(missing["gaps"])
        zero = audit_food.food_evidence([sample(0)], 0)
        self.assertEqual(zero["split_fruits"], [])
        self.assertEqual(zero["max_dose_s"], 0.)
        self.assertEqual(zero["gaps"], [])

    def test_split_and_doneness_reconcile_with_independent_item_observations(self):
        names = [f"AppleW{i}" for i in range(1, 7)]
        active = list(FOODS.keys() - {"Apple"}) + names
        start = sample(0)
        start["facts"]["support"].append(["Apple", "Board"])
        end = sample(.01, active, [cut_event("Apple", names)])
        cooked = sample(.02, active)
        cooked["facts"]["thermal"]["stove_on"] = True
        cooked["facts"]["thermal"]["items"][names[0]].update(
            heating=True, dose_s=.01, in_pot=True)
        out = audit_food.food_evidence([start, end, cooked], .02)
        self.assertEqual(out["gaps"], [])
        self.assertEqual(out["issues"], [])
        self.assertEqual(out["split_fruits"], ["Apple"])
        self.assertEqual(out["foods"]["Apple"]["active_parts"], names)
        self.assertEqual(out["foods"]["Apple"]["parts"][names[0]]["max_dose_s"], .01)
        broken = sample(.01, active[:-1], [cut_event("Apple", names)])
        bad = audit_food.food_evidence([start, broken], .01)
        self.assertTrue(bad["issues"])

    def test_exposure_gates_and_state_thresholds(self):
        row = sample(0)
        row["facts"]["thermal"]["items"]["Pear"].update(dose_s=12., heating=True)
        bad = audit_food.food_evidence([row], 0)
        self.assertTrue(any("heating" in issue for issue in bad["issues"]))
        self.assertTrue(any("state" in issue for issue in bad["issues"]))

    def test_score_passing_missing_ingredient_and_floor_support_are_detected(self):
        start = sample(0.)
        children = [f"AppleW{i}" for i in range(1, 7)]
        active = list(FOODS.keys() - {"Apple"}) + children
        end = sample(1/120, active, [cut_event("Apple", children)])
        broken = audit_food.food_evidence([start, end], 1/120)
        self.assertTrue(any("board" in issue.lower() for issue in broken["issues"]))
        checked = audit_food.cross_check("D1", audit_food.food_evidence([start], 0),
                                         {"soft_pot": {"ever_met": True, "final": True}})
        self.assertTrue(any("soft_pot" in issue for issue in checked))

    def test_impossible_heating_time_is_flagged(self):
        start, end = sample(0.), sample(.1)
        end["facts"]["thermal"]["stove_on"] = True
        end["facts"]["thermal"]["items"]["Apple"].update(
            dose_s=12., heating=True, in_pot=True, state="soft")
        audit = audit_food.food_evidence([start, end], .1)
        self.assertTrue(any("exceeds" in issue for issue in audit["issues"]))

    def test_physics_headline_counts_episodes_and_independent_channel_coverage(self):
        names = [f"AppleW{i}" for i in range(1, 7)]
        active = list(FOODS.keys() - {"Apple"}) + names
        start = sample(0)
        start["facts"]["support"] = [["Apple", "Board"]]
        # Both thermal states were already present when the observation window opened.
        start["facts"]["thermal"]["stove_on"] = True
        start["facts"]["thermal"]["items"]["Pear"].update(state="soft", dose_s=12.)
        start["facts"]["thermal"]["items"]["TomatoRight"].update(state="overdone", dose_s=32.)
        end = sample(1/120, active, [cut_event("Apple", names)])
        for name in ("Pear", "TomatoRight"):
            end["facts"]["thermal"]["items"][name] = start["facts"]["thermal"]["items"][name]
        missing_temp, missing_cut = sample(0), sample(0)
        missing_temp["facts"]["thermal"] = None
        missing_cut["facts"]["cuts"] = None
        missing_items = sample(0)
        missing_items["facts"]["thermal"]["items"] = {}
        trails = [[start, end], [sample(0)], [missing_temp], [missing_cut], [missing_items]]

        def headline(trails):
            reports = [audit_food.food_evidence(trail, trail[-1]["t"]) for trail in trails]
            rows = [dict(status="completed", physics=r, issues=r["issues"]) for r in reports]
            rows.append(dict(status="pending"))
            return audit_food.metrics(dict(rules={}, episodes=rows))["physics"]

        result = headline(trails)
        self.assertEqual(result["split_episodes"], dict(count=1, known_episodes=4))
        self.assertEqual(result["split_fruits"], dict(count=1, known_episodes=4))
        self.assertEqual(result["generated_wedges"], dict(count=6, known_episodes=4))
        self.assertEqual(result["stove_on_episodes"], dict(count=1, known_episodes=4))
        for key in ("positive_dose_episodes", "soft_episodes", "overdone_episodes"):
            self.assertEqual(result[key], dict(count=1, known_episodes=3))
        self.assertEqual(result["max_item_dose_s"], dict(value=32., known_episodes=3))
        zero = headline([[sample(0)]])
        self.assertTrue(all(row.get("count", row.get("value")) == 0 and row["known_episodes"] == 1
                            for row in zero.values()))
        unknown = headline([[missing_temp]])
        self.assertEqual(unknown["soft_episodes"], dict(count=None, known_episodes=0))
        self.assertEqual(unknown["max_item_dose_s"], dict(value=None, known_episodes=0))

    def test_loss_and_recovery_keep_event_and_terminal_semantics(self):
        task = load_catalog()["A2"]
        seq = [(False, False), (True, False), (True, True), (True, False), (True, True)]
        timeline = [{"t": i, "states": dict(zip(["cut_apple", "on_board"], states))}
                    for i, states in enumerate(seq)]
        result = audit_food.criterion_history(task, timeline)
        self.assertEqual(result["cut_apple"]["losses"], 0)
        self.assertEqual(result["on_board"]["recoveries"], 1)
        self.assertEqual(result["on_board"]["after"], ["cut_apple"])
        self.assertTrue(result["on_board"]["final"])
