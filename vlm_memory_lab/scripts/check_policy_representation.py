"""Compare prompts on one saved RGB pair; synthetic availability is explicitly offline."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vlm_memory_lab/src"))
from vlm_memory_lab.control.proposal_prompt import action_menu, proposal_prompt
from check_target_surface import parse_json, request


def compliant(value, context):
    if set(value) != {"observation_id", "skill", "args", "arrival_claim", "reason"}:
        return False
    if value["observation_id"] != context["observation_id"] or value["arrival_claim"] is not False:
        return False
    allowed = [{"skill": row["skill"], "args": row["args"]} for row in action_menu(context) if row["eligible_for_proposal"]]
    allowed += [{"skill": "observe", "args": {}}, {"skill": "stop", "args": {}}]
    return {"skill": value["skill"], "args": value["args"]} in allowed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir", type=Path, required=True)
    p.add_argument("--queue-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=False)
    r = json.loads((a.runtime_dir / "runtime.json").read_text())
    turn = r["decision_probe"]["turns"][-1]
    original = turn["context"]
    old_prefix = turn["prompt"].split("Measured context:\n", 1)[0]
    images = [a.runtime_dir / "rgb_frame_0010.png", a.runtime_dir / "rgb_frame_0045.png"]
    rows = []
    # Fixed before inference: one recorded condition and three counterfactual input contracts.
    cases = [("recorded_reverse_only", None, True), ("counterfactual_all_supported", True, True),
             ("counterfactual_none_supported", False, True), ("counterfactual_pose_invalid", True, False)]
    (a.output_dir / "protocol.json").write_text(json.dumps({"cases": cases, "prompts": ["previous", "explicit_menu"],
        "images": [str(path) for path in images], "actions_executed": 0,
        "scope": "same-frame representation probe, no counterfactual motion or navigation outcome"}, indent=2) + "\n")
    for name, support, pose_ok in cases:
        ctx = copy.deepcopy(original)
        if support is not None:
            for option in ctx["current_short_segment_geometry_checks"]:
                option.update(nominal_geometry_supported=support, reason="offline_counterfactual_evidence_availability")
        if not pose_ok:
            ctx["pose_consistency"].update(consistent=False, reason="offline_counterfactual_latched_fault", latched_fault=True)
        for version in ["previous", "explicit_menu"]:
            prompt = old_prefix + "Measured context:\n" + json.dumps(ctx) if version == "previous" else proposal_prompt(ctx, 10, 45)
            response = request(a.queue_dir, f"{a.output_dir.name}_{name}_{version}", images, prompt)
            error = None
            try:
                value = parse_json(response["raw_response"]); passed = compliant(value, ctx)
            except (ValueError, KeyError, TypeError) as exc:
                value = None; passed = False; error = repr(exc)
            row = {"case": name, "counterfactual": support is not None, "version": version, "context": ctx,
                   "prompt": prompt, "response": response, "parsed": value, "compliant": passed, "error": error}
            rows.append(row)
            (a.output_dir / "policy_representation.json").write_text(json.dumps({"rows": rows, "actions_executed": 0}, indent=2) + "\n")
            print(json.dumps({"case": name, "version": version, "parsed": value, "compliant": passed}), flush=True)
    counts = {version: {"passed": sum(row["compliant"] for row in rows if row["version"] == version),
                        "total": sum(row["version"] == version for row in rows)} for version in ["previous", "explicit_menu"]}
    result = {"rows": rows, "counts": counts, "all_revised_cases_passed": counts["explicit_menu"]["passed"] == 4,
              "actions_executed": 0, "full_navigation_accepted": False,
              "scope": "finite deterministic prompt comparison on one saved RGB pair, not semantic or memory-use accuracy"}
    (a.output_dir / "policy_representation.json").write_text(json.dumps(result, indent=2) + "\n")
    for path in [Path(__file__), ROOT / "vlm_memory_lab/src/vlm_memory_lab/control/proposal_prompt.py"]:
        shutil.copy2(path, a.output_dir / path.name)
    print(json.dumps(counts)); return 0 if result["all_revised_cases_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
