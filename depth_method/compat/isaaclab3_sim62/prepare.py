"""Prepare a new Sim 6.2 evaluation for the frozen release or an explicit candidate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id", action="append", help="Prepare only these registered cases; default is cases 01–12")
    args = parser.parse_args()
    prepare_output(args.output,args.case_id)


def prepare_output(output,case_ids=None,candidate=None,gate_path=None,*,final_plan=None):
    if candidate is None:
        spec = importlib.util.spec_from_file_location("final_v4_entry", ROOT / "depth_method/scripts/run_v4final.py")
        final = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(final)
        return final.prepare_final(output, case_ids)
    if gate_path is None:
        raise ValueError('A complete engineering receipt for the candidate is required')
    manifest, hashes = candidate.verify()
    old_gate = Path(gate_path).resolve()
    candidate.verify_gate(old_gate)
    revision = manifest['selected_version']
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    selection = read(ROOT / "classroom_scene/current_evaluation.json")
    suite = read(ROOT / selection["cases"])
    candidate.current.verify_current(candidate)
    shutil.copy2(ROOT / "classroom_scene/current_evaluation.json", output / "registration_before.json")
    shutil.copy2(ROOT / selection["cases"], output / "cases20_original.json")
    write(output / "protected_before.json", {
        "depth_method/v4_final_selection.json": sha(ROOT / "depth_method/v4_final_selection.json"),
        "depth_method/releases/rgbd-v4final/release_selection.json": sha(ROOT / "depth_method/releases/rgbd-v4final/release_selection.json"),
        str((candidate.RELEASE/'source_sha256.json').relative_to(ROOT)): sha(candidate.RELEASE / "source_sha256.json"),
        **selection["map_and_suite_sha256"],
    })
    gate_dir = output / "engineering"
    gate_dir.mkdir()
    shutil.copy2(old_gate, gate_dir / "frozen_policy_gate.json")
    shutil.copy2(old_gate.parent / "engineering_tests.xml", gate_dir / "engineering_tests.xml")
    selected = suite["cases"][:12] if not case_ids else [
        case for case in suite["cases"] if case["id"] in case_ids]
    if case_ids and (len(set(case_ids)) != len(case_ids)
                         or {case["id"] for case in selected} != set(case_ids)):
        raise ValueError("Each requested case must be a unique registered case")
    records = []
    # One source snapshot is shared read-only; each native process has isolated state.
    source = output / "frozen_source"
    shutil.copytree(candidate.RELEASE / "source", source, symlinks=True)
    # Rebase links in the new snapshot so they keep the frozen dependency targets.
    for base, directories, files in os.walk(candidate.RELEASE / 'source', followlinks=False):
        for name in directories + files:
            original = Path(base) / name
            if original.is_symlink():
                copied = source / original.relative_to(candidate.RELEASE / 'source')
                target = original.resolve(strict=True)
                copied.unlink()
                copied.symlink_to(os.path.relpath(target, copied.parent), target_is_directory=target.is_dir())
    if any(sha(source / p) != h for p, h in hashes.items()):
        raise RuntimeError("Prepared policy source differs from the frozen source")
    write(output / "frozen_source_sha256.json", hashes)
    scene = (ROOT / selection["scene_usd"]).resolve()
    wrapper = output / "scene_input.usda"
    wrapper.write_text(candidate.current.scene_input_content(scene))
    manifest = dict(suite, cases=selected)
    write(output / "setup_manifest.json", manifest)
    for case in selected:
        folder = output / "runs" / case["id"]
        folder.mkdir(parents=True)
        # The admitted policy still uses the common read-only source. Keep a
        # byte-identical per-case archive for the independent lease replay.
        for relative, expected in hashes.items():
            archived = folder / "source_snapshot" / relative
            archived.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, archived)
            if sha(archived) != expected:
                raise RuntimeError("Per-case policy archive differs from frozen source")
        duration = 240.0 if case.get("warmup_category") else 120.0
        job = dict(workspace=str(ROOT), policy_root=str(source / "depth_method"),
            case_id=case["id"], cases=str(output / "setup_manifest.json"), scene=str(wrapper),
            scope="navigation", speed_rad_s=.6, duration_s=duration,
            semantic_detector=True, goal_profile=revision, peek_side=0,
            port_offset=0, restore_session=None,
            nav3d_config_file=Path(candidate.PROFILE).name,
            nav3d_config_sha256=sha(source / candidate.PROFILE),
            infrastructure_variant="isaaclab3_sim62_explicit_adapter",
            renderer="isaacsim_rtx", physics_backend="isaacsim_physx")
        if final_plan:
            job.update(policy_variant=final_plan['policy_variant'],
                       fridge_prompt_override=final_plan['semantic_prompt_override']['fridge'][0])
            if final_plan['continuous_trial']:
                job['continuous_trial'] = final_plan['continuous_trial']
        write(folder / "run_config.json", job)
        records.append(dict(case=case["id"], duration_s=duration, source=case.get("warmup_category"), target=case["target"]))
    preflight = output / "preflight"
    preflight.mkdir()
    job = read(output / "runs" / selected[0]["id"] / "run_config.json")
    # Construct the file transport for the original contract, but instantiate no policy/model.
    job.update(semantic_detector=True, preflight_only=True)
    write(preflight / "run_config.json", job)
    write(output / "experiment_plan.json", dict(
        schema_version=1, policy=revision, frozen_policy_source_files=len(hashes),
        source_unchanged=True, map=selection["selected_scene"], suite=selection["selected_suite"],
        cases=records, attempts_per_case=1, automatic_policy_tuning=False,
        runtime="Isaac Lab 3.0.0 / Isaac Sim 6.2.0.0", renderer_comparison_case=None if case_ids else "kitchen20_03",
        requested_renderers=["isaacsim_rtx"] if case_ids else ["newton_warp", "ovrtx", "isaacsim_rtx"],
        original_scene_string=suite["scene"], resolved_registered_scene=str(scene),
        scene_path_adaptation="new evaluation wrapper only; historical paths and registered inputs unchanged",
        baseline_physics="Isaac Sim PhysX", original_gate_reused=final_plan is not None,
        runtime_compatibility_requires_new_native_preflight=True,
        video=dict(width=640, height=360, fps=5, embed="base64 video/mp4"),
        real_time_accepted=False, hardware_accepted=False, **(final_plan or {})))
    print(json.dumps(dict(output=str(output), cases=len(records), source_files=len(hashes))))


if __name__ == "__main__":
    main()
