"""Exercise checkpoint integrity, depth occlusion memory and takeover safety."""

from __future__ import annotations

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if not SCRIPTS.exists():
    SCRIPTS = Path(__file__).parent
STORE = runpy.run_path(str(SCRIPTS / "navigation_batch_store.py"))
EXPLORATION = runpy.run_path(str(SCRIPTS / "navigation_exploration.py"))


class TinyGrid:
    """A small known map for checking observed versus occluded space."""

    def __init__(self) -> None:
        self.safe = np.ones((20, 20), dtype=bool)
        self.origin = np.array([-0.5, -0.5])
        self.resolution = 0.1

    def to_cell(self, position: np.ndarray) -> tuple[int, int]:
        """Convert world coordinates into a cell."""
        cell = np.floor((position[:2] - self.origin) / self.resolution).astype(int)
        return int(cell[0]), int(cell[1])

    def is_safe(self, position: np.ndarray) -> bool:
        """Test map bounds."""
        x, y = self.to_cell(position)
        return 0 <= x < 20 and 0 <= y < 20

    def plan(self, start: np.ndarray, goal: np.ndarray) -> list:
        """Return a straight route in this obstacle-free fixture."""
        return [start.tolist(), goal.tolist()]


class BulkNavigationTests(unittest.TestCase):
    """Validate failure-sensitive behavior of the batch pipeline."""

    def test_depth_occlusion_does_not_mark_hidden_space_seen(self) -> None:
        """A close depth surface must block coverage beyond it."""
        grid = TinyGrid()
        # Camera looks along base +X, with camera right pointing toward base -Y.
        transform = [[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0.65, 1]]
        calibration = {
            "base_from_camera_usd_row_vector": transform,
            "K": [[100, 0, 100], [0, 100, 100], [0, 0, 1]],
            "resolution_hw": [200, 200],
        }
        memory = EXPLORATION["ExplorationMemory"](grid, calibration, {})
        position = np.array([0.0, 0.0, 0.0])
        memory.observe(np.full((200, 200), 0.35), position, 0)
        near_x, near_y = grid.to_cell(np.array([0.25, 0.05]))
        far_x, far_y = grid.to_cell(np.array([1.05, 0.05]))
        self.assertTrue(memory.seen[near_y, near_x])
        self.assertFalse(memory.seen[far_y, far_x])
        choice = memory.choose(position)
        self.assertIsNotNone(choice)
        self.assertGreaterEqual(np.linalg.norm(np.array(choice[0][-1]) - position[:2]), 0.65)
        memory.observe(np.full((200, 200), 3.0), position, 0)
        self.assertTrue(memory.seen[far_y, far_x])

    def test_human_command_expires_and_requires_explicit_release(self) -> None:
        """Stale or removed takeover messages must stop rather than resume autonomous motion."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "command.json"
            mux = EXPLORATION["CommandMux"](path, True)
            expert = np.array([0.15, 0.1])
            path.write_text(
                json.dumps(
                    {"task_id": "task", "takeover": True, "valid_until_unix_s": 100.5, "v_m_s": 3, "w_rad_s": -3}
                )
            )
            command = mux.resolve("task", expert, 100)
            self.assertEqual(command.source, "human")
            self.assertAlmostEqual(command.linear, 0.18)
            self.assertAlmostEqual(command.angular, -0.6)
            self.assertEqual(mux.resolve("task", expert, 101).linear, 0)
            path.unlink()
            self.assertEqual(mux.resolve("task", expert, 102).source, "human_watchdog_stop")
            path.write_text(json.dumps({"task_id": "task", "takeover": False}))
            self.assertEqual(mux.resolve("task", expert, 103).source, "automatic_expert")

    def test_uncommitted_attempt_is_counted_but_can_resume(self) -> None:
        """A process interruption must retain its attempt ID without consuming failure retries."""
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            STORE["write_json"](
                batch / "attempt_intents/task_000000_a00.json",
                {
                    "task_id": "task_000000",
                    "attempt_id": "task_000000_a00",
                },
            )
            attempts = STORE["collect_attempts"](batch)
            self.assertEqual(len(attempts["task_000000"]), 1)
            self.assertEqual(attempts["task_000000"][0]["outcome"], "uncommitted_interruption")
            self.assertEqual(STORE["attempt_budget_used"](attempts["task_000000"]), 0)

    def test_corrupted_committed_trajectory_is_rejected(self) -> None:
        """Resume must detect a changed data artifact behind a valid completion marker."""
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            episode = batch / "physics/n2/task_000000_a00"
            episode.mkdir(parents=True)
            (episode / "trajectory.npz").write_bytes(b"recording")
            STORE["write_json"](
                episode / "qa.json",
                {"source_hashes": {"trajectory.npz": STORE["hash_file"](episode / "trajectory.npz")}},
            )
            STORE["write_json"](
                episode / "complete.json",
                {
                    "task_id": "task_000000",
                    "attempt_id": "task_000000_a00",
                    "accepted": True,
                    "committed": True,
                    "outcome": "success",
                    "qa_sha256": STORE["hash_file"](episode / "qa.json"),
                },
            )
            self.assertEqual(len(STORE["collect_attempts"](batch)), 1)
            (episode / "trajectory.npz").write_bytes(b"changed recording")
            with self.assertRaisesRegex(RuntimeError, "checksum failed"):
                STORE["collect_attempts"](batch)


if __name__ == "__main__":
    unittest.main()
