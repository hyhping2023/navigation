"""Exercise alignment, split leakage, causal inference and loss normalization."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from navigation_training_fixture import create_export

from training.data import EpochDistributedSampler, EvaluationSampler, NavigationDataset, build_windows, read_manifest
from training.inference import PolicyRunner
from training.model import InputDtypeFrozenBatchNorm2d, NavigationPolicy, prepare_observations
from training.objective import accumulate_metrics, compute_loss, finalize_metrics


class NavigationTrainingTests(unittest.TestCase):
    """Use actual H.264 decoding and numerical model checks with a tiny fixture."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create a single isolated export and an inexpensive model configuration."""
        torch.set_num_threads(2)
        cls.temporary = tempfile.TemporaryDirectory(prefix="navigation_train_test_")
        cls.root = Path(cls.temporary.name)
        create_export(cls.root)
        cls.config = json.loads((Path(__file__).resolve().parents[1] / "config/navigation_rgbd_gru.json").read_text())
        cls.config.update(
            image_size=32, clip_length=4, burn_in=1, train_stride=2, hidden_size=16, gru_layers=1, num_workers=0
        )

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove fixture media and arrays."""
        cls.temporary.cleanup()

    def test_validation_scores_every_frame_once_and_training_includes_stop(self) -> None:
        """Cover short, partial and long episodes without duplicate held-out labels."""
        for count in range(1, 50):
            rows = [{"episode": "e", "frames": count}]
            windows = build_windows(rows, length=8, burn_in=3, stride=4, training=False)
            scored = [
                index
                for window in windows
                for index in range(window.start, min(count, window.start + 8))
                if index >= window.score_from
            ]
            self.assertEqual(scored, list(range(count)))
            training = build_windows(rows, length=8, burn_in=3, stride=4, training=True)
            self.assertTrue(any(window.score_from <= count - 1 < window.start + 8 for window in training))

    def test_real_decoder_alignment_and_no_privileged_inputs(self) -> None:
        """Check synchronized terminal actions, compact depth, masks and permitted inputs."""
        rows, summary = read_manifest(self.root)
        self.assertEqual(summary["frames"]["train"], 48)
        dataset = NavigationDataset(self.root, [rows[2]], self.config, training=False)
        item = dataset[len(dataset) - 1]
        self.assertEqual(set(item), {"rgb", "depth_mm", "previous_action", "target", "action", "stop", "mask"})
        self.assertEqual(item["rgb"].shape, (4, 3, 32, 32))
        self.assertEqual(item["depth_mm"].dtype, torch.uint16)
        self.assertTrue(item["stop"][-1])
        self.assertTrue(item["mask"][-1])
        self.assertTrue(torch.equal(item["action"][-1], torch.zeros(2)))

    def test_family_split_leakage_rejected(self) -> None:
        """Reject a held-out trajectory sharing a training family even with valid hashes."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            create_export(root)
            index = json.loads((root / "index.json").read_text())
            directory = root / index[2]["directory"]
            metadata = json.loads((directory / "episode.json").read_text())
            metadata["family_id"] = "fixture_00"
            (directory / "episode.json").write_text(json.dumps(metadata))
            marker = json.loads((directory / "complete.json").read_text())
            marker["file_sha256"]["episode.json"] = hashlib.sha256(
                (directory / "episode.json").read_bytes()
            ).hexdigest()
            (directory / "complete.json").write_text(json.dumps(marker))
            index[2]["complete_sha256"] = hashlib.sha256((directory / "complete.json").read_bytes()).hexdigest()
            (root / "index.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "family leaks"):
                read_manifest(root)

    def test_depth_mask_does_not_treat_invalid_values_as_obstacles(self) -> None:
        """Normalize metric depth and mark invalid, near and out-of-range values explicitly."""
        rgb = torch.zeros(1, 1, 3, 1, 6, dtype=torch.uint8)
        depth = torch.tensor([0, 199, 200, 1000, 8000, 8001], dtype=torch.uint16).reshape(1, 1, 1, 1, 6)
        _, encoded = prepare_observations(rgb, depth)
        torch.testing.assert_close(encoded[0, 0, 1, 0], torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0]))
        torch.testing.assert_close(encoded[0, 0, 0, 0], torch.tensor([0.0, 0.0, 0.025, 0.125, 1.0, 0.0]))

    def test_causality_and_streaming_hidden_state(self) -> None:
        """Changing future observations cannot change earlier predictions; streaming agrees."""
        model = NavigationPolicy(self.config, pretrained=False).eval()
        rgb = torch.randint(256, (1, 4, 3, 32, 32), dtype=torch.uint8)
        depth = torch.full((1, 4, 1, 32, 32), 1000, dtype=torch.uint16)
        previous = torch.zeros(1, 4, 2)
        target = torch.zeros(1, dtype=torch.long)
        with torch.no_grad():
            full = model(rgb, depth, previous, target)
            changed = rgb.clone()
            changed[:, 2:] = 255 - changed[:, 2:]
            future = model(changed, depth, previous, target)
            torch.testing.assert_close(full["action"][:, :2], future["action"][:, :2])
            hidden = None
            pieces = []
            for frame in range(4):
                result = model(
                    rgb[:, frame : frame + 1],
                    depth[:, frame : frame + 1],
                    previous[:, frame : frame + 1],
                    target,
                    hidden,
                )
                pieces.append(result["action"])
                hidden = result["hidden"]
            torch.testing.assert_close(full["action"], torch.cat(pieces, dim=1), atol=1e-6, rtol=1e-5)

    def test_frozen_normalization_preserves_bf16_activations(self) -> None:
        """FP32 frozen buffers must not promote a BF16 convolution's output."""
        layer = InputDtypeFrozenBatchNorm2d(4)
        value = torch.rand(2, 4, 8, 8).to(torch.bfloat16)
        output = layer(value)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all())

    def test_masked_accumulation_matches_concatenated_batch_gradient(self) -> None:
        """Loss normalization must agree for microbatches with different valid lengths."""
        parameter = torch.tensor([0.03, 0.1, -0.5], requires_grad=True)
        batch = {
            "action": torch.zeros(3, 4, 2),
            "stop": torch.zeros(3, 4),
            "mask": torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool),
        }
        batch["stop"][2, 1] = 1
        prediction = {"action": parameter[:2].expand(3, 4, 2), "stop_logit": parameter[2].expand(3, 4)}
        whole = compute_loss(prediction, batch, self.config, 20.0)
        reference = torch.autograd.grad(whole, parameter)[0]
        loss = torch.zeros(())
        for index in range(3):
            part = {key: value[index : index + 1] for key, value in batch.items()}
            output = {"action": parameter[:2].expand(1, 4, 2), "stop_logit": parameter[2].expand(1, 4)}
            loss = loss + compute_loss(output, part, self.config, 20.0) * part["mask"].sum() / batch["mask"].sum()
        torch.testing.assert_close(torch.autograd.grad(loss, parameter)[0], reference)

    def test_worker_augmentation_and_shards_are_reproducible(self) -> None:
        """Epoch sample keys reproduce augmentation while evaluation never pads shards."""
        rows, _ = read_manifest(self.root)
        dataset = NavigationDataset(self.root, rows[:2], self.config, training=True)
        self.assertTrue(torch.equal(dataset[(2, 0)]["rgb"], dataset[(2, 0)]["rgb"]))
        self.assertFalse(torch.equal(dataset[(2, 0)]["rgb"], dataset[(3, 0)]["rgb"]))
        sampler = EpochDistributedSampler(dataset, num_replicas=4, rank=1, seed=3, drop_last=True)
        sampler.set_epoch(9)
        self.assertTrue(all(epoch == 9 for epoch, _ in sampler))
        all_indices = [index for rank in range(4) for index in EvaluationSampler(7, rank, 4)]
        self.assertEqual(sorted(all_indices), list(range(7)))

    def test_metrics_ignore_padding_and_count_stop_events(self) -> None:
        """Verify masked false positives and physical velocity units."""
        batch = {
            "action": torch.zeros(1, 3, 2),
            "stop": torch.tensor([[0.0, 1.0, 0.0]]),
            "mask": torch.tensor([[True, True, False]]),
        }
        prediction = {
            "action": torch.tensor([[[0.1, 0.2], [0.0, 0.0], [100.0, 100.0]]]),
            "stop_logit": torch.tensor([[-10.0, 10.0, 10.0]]),
        }
        totals = torch.zeros(6, dtype=torch.float64)
        accumulate_metrics(prediction, batch, totals)
        metrics = finalize_metrics(totals, self.config["action_scale"])
        self.assertEqual(metrics["frames"], 2)
        self.assertEqual(metrics["stop_f1"], 1.0)
        self.assertAlmostEqual(metrics["v_mae_m_s"], 0.05)

    def test_portable_policy_runner_resets_and_stops(self) -> None:
        """Load without DeepSpeed and zero both velocity channels for stop predictions."""
        model = NavigationPolicy(self.config, pretrained=False)
        with torch.no_grad():
            model.stop_head.weight.zero_()
            model.stop_head.bias.fill_(20)
        checkpoint = self.root / "test_policy.pt"
        torch.save({"format_version": 1, "model": model.state_dict(), "config": self.config}, checkpoint)
        runner = PolicyRunner(checkpoint)
        result = runner.step(
            torch.zeros(1, 3, 32, 48, dtype=torch.uint8),
            torch.full((1, 1, 32, 48), 1000, dtype=torch.uint16),
            torch.zeros(1, 2),
            torch.zeros(1, dtype=torch.long),
        )
        self.assertTrue(torch.equal(result["action"], torch.zeros(1, 2)))
        self.assertIsNotNone(runner.hidden)
        runner.reset()
        self.assertIsNone(runner.hidden)


if __name__ == "__main__":
    unittest.main()
