"""Prepare and inspect pure-RGB, physically executed discrete navigation batches."""

from __future__ import annotations

import argparse
import json
import math
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


def components(workspace: Path) -> dict:
    return runpy.run_path(str(workspace / "scripts/navigation_batch_store.py"))


def prepare(workspace: Path, output: Path, *, episodes: int = 200, seed: int = 20261019,
            purpose: str = "production") -> dict:
    """Sample fresh safe starts, preserve family splits, and freeze the RGB/action contract."""
    if episodes % 5 or episodes <= 0:
        raise ValueError("Use a positive multiple of five for equal category quotas")
    store = components(workspace)
    discrete = store["read_json"](workspace / "config/discrete_collection.json")
    actions = runpy.run_path(str(workspace / "scripts/discrete_navigation_actions.py"))
    actions["validate_action_contract"](discrete)
    discrete.update(accepted_episode_target=episodes, accepted_per_category=episodes // 5,
                    candidate_tasks=episodes * 2, seed=seed)
    config = store["read_json"](workspace / "config/bulk_collection.json")
    config.update(task_count=episodes * 2, seed=seed, physics_concurrency=1,
                  discrete=discrete, max_attempts=discrete["max_attempts"])
    config["io"]["mode"] = "sync"
    config["search"]["max_episode_seconds"] = discrete["max_episode_seconds"]
    # All source files and quality settings are frozen before starting Kit.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as stream:
        json.dump(config, stream)
        stream.flush()
        manifest = store["prepare_batch"](workspace, Path(stream.name), output,
                                           count=episodes * 2, seed=seed, purpose=purpose)
    plan = store["read_json"](output / "tasks.json")
    helpers = runpy.run_path(str(workspace / "scripts/random_navigation_plan.py"))
    grid = helpers["SafeGrid"](Path(plan["map_workspace"]),
                                plan["collision_circumscribed_radius_m"] + plan["safety_margin_m"])
    # Same target-independent observer anchors as the original navigation pilot.
    plan["observation_points"] = [grid.snap(p).tolist() for p in
        [[-.9, -.95], [1.45, .1], [1.35, 1.2], [.5, 1.35], [-1.05, .6]]]
    plan["policy"] = "Discrete exclusive turn/translation; bounded scans; map-safe target-blind observers"
    plan["record_depth"] = False
    calibration = plan["camera_calibration"]
    for key in ["depth_type", "depth_unit", "valid_depth_range_m"]:
        calibration.pop(key, None)
    quotas = Counter()
    for task in plan["tasks"]:
        name = task["target"]["name"]
        task["search_policy"] = "discrete_bounded_scan"
        task["candidate_role"] = "primary" if quotas[name] < episodes // 5 else "reserve"
        quotas[name] += 1
    # Replace the preparer's four-template pilot figure with this actual batch.
    from PIL import Image, ImageDraw
    scale = 6
    canvas = Image.new("RGB", (grid.image.shape[1] * scale, grid.image.shape[0] * scale + 32), "white")
    canvas.paste(Image.fromarray(grid.image).convert("RGB").resize(
        (grid.image.shape[1] * scale, grid.image.shape[0] * scale), Image.Resampling.NEAREST), (0, 0))
    draw = ImageDraw.Draw(canvas)
    colors = dict(zip(manifest["target_counts"], ["#dd3333", "#3377dd", "#229944", "#bb7700", "#9933bb"]))

    def pixel(point):
        x, y = grid.to_cell(point)
        return x * scale + 3, (grid.image.shape[0] - 1 - y) * scale + 3

    for task in plan["tasks"]:
        if task["candidate_role"] != "primary":
            continue
        x, y = pixel(task["start_xy"])
        yaw = task["start_yaw"]
        end = [task["start_xy"][0] + .12 * math.cos(yaw), task["start_xy"][1] + .12 * math.sin(yaw)]
        color = colors[task["target"]["name"]]
        draw.line([(x, y), pixel(end)], fill=color, width=1)
        draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
    for index, (name, color) in enumerate(colors.items()):
        draw.text((5 + index * 125, grid.image.shape[0] * scale + 6), f"{name}: {episodes//5}", fill=color)
    canvas.save(output / "random_initializations.png")
    (output / "planned_routes.png").unlink(missing_ok=True)
    store["write_json"](output / "tasks.json", plan)
    for name in ["discrete_navigation_actions.py", "discrete_navigation_runtime.py",
                 "discrete_navigation_collection.py", "supervise_discrete_navigation.py", "launch_navigation_sim.py"]:
        shutil.copy2(workspace / "scripts" / name, output / "runtime_snapshot" / name)
    manifest.update(
        schema_version=5,
        learner_inputs=discrete["learner_inputs"],
        learner_output="Six categorical action tokens; simultaneous turn/translation forbidden",
        accepted_episode_target=episodes,
        accepted_category_quotas={name: episodes // 5 for name in manifest["target_counts"]},
        action_vocabulary=dict(enumerate(discrete["action_names"])),
        record_depth=False,
        readiness="ready",
        action_contract=discrete["action_contract"],
        drive_model=discrete["drive_model"],
        reserve_policy="Replace failed tasks from the same category, retain all failed attempts",
        human_interface="Disabled; automatic expert only",
    )
    manifest["source_hashes"].update({str(p.relative_to(output)): store["hash_file"](p)
        for p in [output / "tasks.json", output / "random_initializations.png", *sorted((output / "runtime_snapshot").glob("*.py"))]})
    store["write_json"](output / "manifest.json", manifest)
    store["write_json"](output / "status.json", {
        "phase": "prepared", "started": False,
        "accepted_episode_target": episodes, "candidate_tasks": episodes * 2,
        "action_contract": discrete["action_contract"],
    })
    store["validate_sources"](output)
    return {"batch": str(output), "accepted_episode_target": episodes,
            "candidate_tasks": episodes * 2, "started": False, "readiness": manifest["readiness"]}


def status(batch: Path) -> dict:
    store = runpy.run_path(str(batch / "runtime_snapshot/navigation_batch_store.py"))
    manifest = store["read_json"](batch / "manifest.json")
    attempts = store["collect_attempts"](batch, verify=False)
    accepted = [a for group in attempts.values() for a in group if a["accepted"]]
    rendered = [p for p in (batch / "renders").glob("*/complete.json")]
    return {"batch": str(batch), "accepted_target": manifest["accepted_episode_target"],
            "physical_accepted": len(accepted), "rendered": len(rendered),
            "attempts": sum(map(len, attempts.values())),
            "outcomes": dict(Counter(a["outcome"] for g in attempts.values() for a in g)),
            "action_contract": manifest.get("action_contract", "legacy_eight_tokens"),
            "action_vocabulary": manifest["action_vocabulary"],
            "worker": store["read_json"](batch / "worker_progress.json") if (batch / "worker_progress.json").exists() else None,
            "status": store["read_json"](batch / "status.json"),
            "supervisor": store["read_json"](batch / "supervisor.json") if (batch / "supervisor.json").exists() else None}


def verify(batch: Path) -> dict:
    """Check frozen sources, physical commits, RGB samples, labels and video receipts."""
    import numpy as np
    from PIL import Image

    store = runpy.run_path(str(batch / "runtime_snapshot/navigation_batch_store.py"))
    store["validate_sources"](batch)
    manifest = store["read_json"](batch / "manifest.json")
    vocabulary = [manifest["action_vocabulary"][str(i)] for i in range(len(manifest["action_vocabulary"]))]
    pause_id, arrive_id = vocabulary.index("PAUSE"), vocabulary.index("ARRIVE")
    attempts = store["collect_attempts"](batch)
    action_counts = Counter()
    frames = 0
    renders = sorted((batch / "renders").glob("*/complete.json"))
    for path in renders:
        marker = store["read_json"](path)
        folder = path.parent
        if any(store["hash_file"](folder / name) != expected for name, expected in marker["source_hashes"].items()):
            raise RuntimeError(f"RGB archive checksum mismatch: {folder}")
        labels = np.load(folder / "labels.npz")
        action = labels["action"]
        if len(action) != marker["frames"] or marker["video_decoded_frames"] != len(action):
            raise RuntimeError("Video/label count mismatch")
        if not len(action) or not np.all((action >= 0) & (action < len(vocabulary))) or action[-1] != arrive_id or np.any(action[:-1] == arrive_id):
            raise RuntimeError("Invalid action or terminal label")
        if not np.array_equal(labels["previous_action"], np.r_[pause_id, action[:-1]]):
            raise RuntimeError("Noncausal previous action labels")
        if not np.allclose(np.diff(labels["time_s"]), .1, atol=1e-7):
            raise RuntimeError("RGB labels do not use the exact 10 Hz clock")
        images = sorted((folder / "rgb").glob("frame_*.png"))
        if len(images) != len(action) or list(folder.glob("depth*")):
            raise RuntimeError("Invalid pure RGB modalities or frame count")
        for image in images:
            with Image.open(image) as value:
                if value.size != (640, 480) or value.mode != "RGB":
                    raise RuntimeError("RGB capture profile changed")
                value.verify()
        names = store["read_json"](folder / "episode.json")["action_vocabulary"]
        action_counts.update(names[int(a)] for a in action)
        frames += len(action)
    return {"passed": True, "frozen_sources_valid": True,
            "committed_physical_attempts": sum(len(g) for g in attempts.values()),
            "verified_rgb_episodes": len(renders), "verified_rgb_frames": frames,
            "observed_frame_actions": action_counts,
            "action_contract": manifest.get("action_contract", "legacy_eight_tokens"),
            "action_vocabulary": vocabulary}


def launch(batch: Path, isaac_root: Path, *, phase: str, limit: int | None, port: int) -> None:
    store = runpy.run_path(str(batch / "runtime_snapshot/navigation_batch_store.py"))
    store["validate_sources"](batch)
    manifest = store["read_json"](batch / "manifest.json")
    actions = runpy.run_path(str(batch / "runtime_snapshot/discrete_navigation_actions.py"))
    config = store["read_json"](batch / "batch_config.json")["discrete"]
    if manifest.get("action_contract") != "differential_six_v1" or manifest.get("readiness") != "ready":
        raise ValueError("Prepare a ready six-action batch before launch")
    actions["validate_action_contract"](config)
    if (batch / "STOP").exists():
        raise RuntimeError("STOP is present; remove it explicitly to resume this batch")
    payload = (
        "import asyncio,runpy\n"
        f"discrete_ns=runpy.run_path({str(batch / 'runtime_snapshot/discrete_navigation_runtime.py')!r})\n"
        f"discrete_task=asyncio.ensure_future(discrete_ns['run_batch']({str(batch)!r},"
        f"phase={phase!r},limit={limit!r}))\n"
    )
    subprocess.run([sys.executable, str(isaac_root / "skills/isaac-sim-remote/scripts/isaacsim_send.py"),
        "--host", "127.0.0.1", "--port", str(port), "--context", "discrete_" + batch.name,
        "--fire-and-forget", "--execution-timeout", "0", "--timeout", "30", payload], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261019)
    p.add_argument("--purpose", choices=["production", "smoke"], default="production")
    p = sub.add_parser("launch")
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--isaac-root", type=Path, default=Path("/home/ubuntu/isaacsim"))
    p.add_argument("--phase", choices=["record", "render", "all"], default="all")
    p.add_argument("--limit", type=int)
    p.add_argument("--port", type=int, default=8226)
    for command in ["status", "verify"]:
        p = sub.add_parser(command)
        p.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(prepare(args.workspace, args.output, episodes=args.episodes,
                                 seed=args.seed, purpose=args.purpose), ensure_ascii=False))
    elif args.command == "status":
        print(json.dumps(status(args.batch), indent=2, ensure_ascii=False))
    elif args.command == "verify":
        print(json.dumps(verify(args.batch), indent=2, ensure_ascii=False))
    else:
        launch(args.batch, args.isaac_root, phase=args.phase, limit=args.limit, port=args.port)


if __name__ == "__main__":
    main()
