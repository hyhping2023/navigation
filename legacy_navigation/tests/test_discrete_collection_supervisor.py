"""Protect resume counters and the supervisor's process termination boundary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.supervise_discrete_navigation import alive, counts, stop_instance


class DiscreteSupervisorTests(unittest.TestCase):
    def test_resume_counts_commits_and_does_not_count_completed_frames_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def save(name, value):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))

            save("physics/n1/task_000000_a00/complete.json", {"accepted": True, "outcome": "success"})
            save("physics/n1/task_000000_a00/episode.json", {"physics_states": 121, "task": {"target": {"name": "sink"}}})
            save("physics/n1/task_000000_a00/qa.json", {"action_counts": {"FORWARD": 20, "ARRIVE": 1}})
            save("physics/n1/task_000001_a00/complete.json", {"accepted": False, "outcome": "timeout"})
            save("physics/n1/task_000002_a00/episode.json", {"uncommitted": True})
            save("renders/task_000000_a00/complete.json", {"frames": 11})
            save("worker_progress.json", {"phase": "rgb_replay", "episode": "task_000000_a00", "frame": 11})
            result = counts(root)
            self.assertEqual(result["physical_accepted"], 1)
            self.assertEqual(result["rendered_frames"], 11)
            self.assertEqual(result["active_render_frames"], 0)
            self.assertEqual(result["physical_rgb_frames"], 11)
            self.assertEqual(result["accepted_by_category"], {"sink": 1})
            self.assertEqual(result["physical_action_counts_30hz"], {"FORWARD": 20, "ARRIVE": 1})
            save("worker_progress.json", {"phase": "rgb_replay", "episode": "task_000003_a00", "frame": 16})
            self.assertEqual(counts(root)["active_render_frames"], 16)

    def test_never_terminates_a_live_process_that_is_not_the_owned_isaac(self):
        self.assertTrue(alive(os.getpid()))
        with self.assertRaisesRegex(RuntimeError, "refusing to terminate"):
            stop_instance(os.getpid(), 8229)
        self.assertTrue(alive(os.getpid()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
