from collections import Counter
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from manifest import CARDS, bounds, instance, static_errors
except ImportError:
    CARDS, instance, static_errors = {}, None, None


class ResetTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(instance, "Private reset generator must be importable")

    def test_tasks_and_time_limits(self):
        self.assertEqual(
            set(CARDS), set("P1 P2 U1 U2 U3 U4 U5 T1 T2 T3 T4 F T5 C L1 L2 L3 S1 S2".split())
        )
        for task, card in CARDS.items():
            seconds = (
                60
                if task.startswith(("P", "U"))
                else 180 if task.startswith("L") or task == "S2" else 90
            )
            self.assertEqual(card["timeout_s"], seconds)
            self.assertTrue(card["goals"])
            self.assertGreaterEqual(len(card["counterexamples"]), 2)
            self.assertEqual(card["conditional"], task in ("S1", "S2"))

    def test_independent_split_families_and_matched_hands(self):
        for task in CARDS:
            seen = set()
            for split, n in [("train", 8), ("dev", 8), ("id", 12), ("shift", 12)]:
                if task == "L2" and split == "train":
                    with self.assertRaises(ValueError):
                        instance(task, split, 0)
                    continue
                records = [instance(task, split, i) for i in range(n)]
                ids = {r["physical_id"] for r in records}
                self.assertFalse(ids & seen)
                self.assertEqual(len(ids), n)
                seen.update(ids)
                for r in records:
                    self.assertEqual(len(r["objects"]), 15)
                    self.assertEqual(static_errors(r), [], (r["instance_id"], static_errors(r)))
                    self.assertEqual(r, instance(task, split, r["index"]))
                    lat, yaw = abs(r["dock"]["lateral_offset_m"]), abs(r["dock"]["yaw_offset_deg"])
                    self.assertTrue(
                        0.03 <= lat <= 0.05 and 8 <= yaw <= 12
                        if split == "shift"
                        else lat <= 0.02 and yaw <= 5
                    )
                if task in ("P1", "F", "C", "U3") and split in ("id", "shift"):
                    k = {"P1": "hand", "F": "target_side", "C": "prep_hand", "U3": "direction"}[task]
                    self.assertEqual(sorted(Counter(r["roles"][k] for r in records).values()), [6, 6])
        for split in ("dev", "id", "shift", "train"):
            a, b = instance("P1", split, 0), instance("P2", split, 0)
            for field in ("physical_id", "objects", "dock", "regions", "door_angle_deg"):
                self.assertEqual(a[field], b[field])
            self.assertEqual(a["roles"]["hand"], b["roles"]["receiver"])

    def test_physical_preconditions_and_frame(self):
        for i in range(12):
            for s in ("id", "shift"):
                f = instance("F", s, i)
                bottles = ["FridgeBottle_A", "FridgeBottle_B"]
                by_x = sorted(bottles, key=lambda o: f["objects"][o]["position_m"][0])
                self.assertEqual(f["roles"]["target"], by_x[int(f["roles"]["target_side"] == "left")])
                t4 = instance("T4", s, i)
                self.assertEqual(t4["objects"]["Cup_A1"]["support"], "Plate_A1")
                p = t4["objects"]["Plate_A1"]["position_m"]
                self.assertAlmostEqual(t4["objects"]["Cup_A1"]["position_m"][2] - 0.05, p[2] + 0.01)
                self.assertGreaterEqual(
                    math.dist(p[:2], t4["regions"]["serving_ring"]["center_m"][:2]), 0.15
                )
                u1 = instance("U1", s, i)["objects"]["WaterBottle_A"]
                self.assertAlmostEqual(u1["position_m"][2], 0.881, places=4)
                self.assertAlmostEqual(
                    1 - 2 * sum(a * a for a in u1["orientation_xyzw"][:2]), 0, places=6
                )
        s = instance("C", "dev", 0)
        self.assertAlmostEqual(s["objects"]["Knife_B"]["position_m"][2], 0.872, places=4)
        s["objects"]["Knife_B"]["position_m"][0] = 5.0
        self.assertTrue(static_errors(s))

    def test_base_collision_and_refrigerator_reach_screen(self):
        for task in CARDS:
            r = instance(task, "dev", 0)
            self.assertTrue(r["gates"]["dock_footprint_clear"])
        r = instance("F", "shift", 5)
        self.assertGreater(r["gates"]["fridge_dock_search"]["evaluated"], 100)
        self.assertTrue(r["gates"]["range_limited"])
        self.assertEqual(r["gates"]["release_status"], "range_limited")
        r["dock"]["position_m"] = [1.62, 0.75, 0]
        self.assertTrue(static_errors(r))

    def test_cutting_board_uses_measured_flat_surface(self):
        for task in CARDS:
            for split in ("dev", "shift"):
                for i in range(8 if split == "dev" else 12):
                    r = instance(task, split, i)
                    for name, pose in r["objects"].items():
                        if pose["support"] == "CuttingBoard":
                            bx, by, bz = bounds(name, pose)
                            self.assertGreaterEqual(bx[0], 0.7489)
                            self.assertLessEqual(bx[1], 0.9911)
                            self.assertGreaterEqual(by[0], 2.0999)
                            self.assertLessEqual(by[1], 2.4361)
                            self.assertAlmostEqual(bz[0], 0.872, places=5)

    def test_workflow_second_portion_starts_off_board(self):
        for split in ("dev", "id", "shift", "train"):
            for i in range(8 if split in ("dev", "train") else 12):
                r = instance("L3", split, i)
                self.assertEqual(r["objects"]["Carrot_B"]["support"], "TableB")
                c = r["objects"]["Carrot_B"]["position_m"]
                self.assertGreater(math.dist(c[:2], r["regions"]["cut_line"]["center_m"][:2]), 0.15)

    def test_generate_private_files_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as temp:
            for i in range(2):
                d = Path(temp) / str(i)
                proc = subprocess.run(
                    [sys.executable, str(HERE / "manifest.py"), "generate", "--output", str(d)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                rows = (d / "dev.jsonl").read_bytes()
                self.assertEqual(len(rows.splitlines()), 19 * 8)
                self.assertEqual((d / "dev.jsonl").stat().st_mode & 0o077, 0)
                summary = json.loads((d / "index.json").read_text())
                self.assertEqual(summary["splits"]["dev"]["sha256"], hashlib.sha256(rows).hexdigest())
                if i:
                    self.assertEqual(rows, (Path(temp) / "0" / "dev.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
