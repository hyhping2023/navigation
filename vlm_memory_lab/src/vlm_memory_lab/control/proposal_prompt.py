"""Expose geometric eligibility to the VLM without selecting its next action."""
import json


def action_menu(context):
    checks = {row["direction"]: row for row in context["current_short_segment_geometry_checks"]}
    pose_ok = context["pose_consistency"].get("consistent") is True
    target_ok = context["target_relative_measurement"].get("valid") is True
    menu = []
    for direction, skill, amount_name, amount in [
        ("forward", "translate", "signed_distance_m", .01),
        ("reverse", "translate", "signed_distance_m", -.01),
        ("left", "rotate", "signed_angle_deg", 3),
        ("right", "rotate", "signed_angle_deg", -3),
    ]:
        row = checks.get(direction, {})
        supported = row.get("nominal_geometry_supported") is True
        menu.append({"direction": direction, "eligible_for_proposal": pose_ok and target_ok and supported,
                     "skill": skill, "args": {amount_name: amount, "speed_mode": "slow"},
                     "reason": "pose_invalid" if not pose_ok else "target_invalid" if not target_ok else row.get("reason", "missing_geometry")})
    return menu


def proposal_prompt(context, entry_frame_id, current_frame_id):
    menu = action_menu(context)
    allowed = [{"skill": row["skill"], "args": row["args"]} for row in menu if row["eligible_for_proposal"]]
    allowed += [{"skill": "observe", "args": {}}, {"skill": "stop", "args": {}}]
    blocked = [row["direction"] for row in menu if not row["eligible_for_proposal"]]
    policy = (
        'Choose one next bounded skill. The action eligibility below is mandatory. '
        'A blocked direction means its swept body volume is NOT proven clear, even if the RGB looks open. '
        'Do not propose a blocked direction. Eligibility is evidence availability, not motor authorization. '
        'Observe and stop are always available. Reverse is optional, never an automatic fallback.\n'
        + 'Blocked directions: ' + json.dumps(blocked) + '\n'
        + 'Allowed proposals: ' + json.dumps(allowed) + '\n'
        + 'Choose from this list using the target state and images. If useful progress is unsupported, observe or stop. '
        'Being outside the arrival band does not require waiting; it also does not override a blocked direction. '
        'Unused distance from the previous request must not be automatically completed. '
        'Finishing an action does not mean arrival. A separate runtime rechecks any proposal before execution. '
        'Return only JSON {"observation_id":integer,"skill":"translate|rotate|observe|stop",'
        '"args":object,"arrival_claim":false,"reason":"one sentence"}. '
        'Copy the current observation_id and use exactly one listed skill/args pair.\n'
    )
    images = f'Image-1: <image> (entry frame {entry_frame_id})\nImage-2: <image> (current frame {current_frame_id})\n'
    return policy + images + 'Measured context:\n' + json.dumps(context)
