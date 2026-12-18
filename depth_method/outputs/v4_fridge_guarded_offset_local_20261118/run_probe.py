"""Validate the stage-two-only fallback and exercise its local approach."""

from copy import copy, deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CASE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_white_mini_fridge_20261118_v1/runs/kitchen20_12'
PRIOR = OUT.with_name('v4_fridge_tangent_local_20261118')
sys.path[:0] = [str(OUT / 'source'), str(CASE / 'source_snapshot/depth_method'),
               str(CASE / 'source_snapshot/our_method'), str(PRIOR)]

from rgbd_v4 import navigation_core
from rgbd_v4.staging_plan import release

import probe


def validate_guards():
    frame = probe.archived_frame(1697)

    # Controlled fixture: replace occupancy with a fully measured open map.
    # This fixture never enters the blocked-case motion test.
    p, pose = probe.setup()
    p.grid.occupied.fill(False)
    p.grid.observed_free.fill(True)
    assert p._select_dock(frame, pose)
    assert 'offset_approach' not in p.committed_staging
    centered = dict(selected_center=p.staging_region['center'], offset_approach=False)

    p, pose = probe.setup()
    assert not p._select_dock(probe.archived_frame(1698), pose), 'No current depth or front at that timestamp'
    assert p.committed_staging is None

    p, pose = probe.setup()
    p.stage = 3
    assert not p._select_dock(frame, pose) and p.committed_staging is None

    p, pose = probe.setup()
    p.grid.active_pending = True
    assert not p._select_dock(frame, pose) and p.committed_staging is None

    return dict(centered_available_uses_normal=centered, missing_current_front_holds=True,
                stage3_cannot_activate_fallback=True, map_update_pending_holds=True)


def next_view(p, run, renderer, label):
    frame = renderer.capture(run.sequence, run.pose, label)
    p._front_update_semantics(frame, run.pose)
    return frame


def blocked_run():
    p, origin = probe.setup()
    frame = probe.archived_frame(1697)
    assert p._select_dock(frame, origin)
    selected = dict(p.staging_region)
    assert selected['offset_approach']['unavailable_centered_candidates'] == 9
    print(json.dumps(dict(selected=selected)), flush=True)
    assert abs(selected['offset_approach']['lateral_offset_m'] + .18) < 1e-9

    run = probe.KinematicRun(p, origin)
    renderer = probe.Renderer(origin)
    renderer.directory = OUT / 'rtx'
    path = p.transit_path
    assert run.transit(path)
    staged = run.pose.copy()
    p.transit_path = None
    p.transit_role = None
    p.staging_orientation = dict(started_s=run.stamp, observe_since_s=None)
    for _ in range(int(10 * p.op['staging_observe_s']) + 10):
        frame = next_view(p, run, renderer, 'orient')
        command = p._orient_staging(frame, run.pose, bool(np.max(abs(run.applied)) <= .005))
        if p.stage == 3:
            break
        assert run.move(command, 'orient')
    assert p.stage == 3
    print(json.dumps(dict(stage3_s=run.stamp, staging_pose=staged.tolist())), flush=True)

    check = copy(p)
    check.local_confirmation_sources = set()
    check.target = copy(p.target)
    check.local_edge = copy(p.local_edge)
    check.local_edge.track = check.target
    missing = replace(frame, depth_m=np.full_like(frame.depth_m, np.nan))
    check.target.observe_depth(missing, run.pose)
    assert not check._front_align(missing, run.pose, True).any()
    assert check.status == 'v37_wait_for_associated_front'

    trials = []
    approach_start = run.pose.copy()
    release_checked = False
    for _ in range(int(10 * p.op['local_entry_reference_max_s'])):
        stopped = bool(np.max(abs(run.applied)) <= .005)
        command = p._front_align(frame, run.pose, stopped)
        trials.append(dict(sequence=frame.sequence, pose=run.pose.tolist(), status=p.status, stage=p.stage,
            applied=run.applied.tolist(), requested=command.tolist(), stopped=stopped,
            range=p.range_result, arrival=p.arrival_result,
            image_center_error=p.live_target.get('center_error')))
        if not release_checked and p.status == 'v4_front_aligned_entry_committed':
            check = copy(p)
            check.local_confirmation_sources = set()
            check.staging_plan_events = list(p.staging_plan_events)
            check.travel_history = deepcopy(p.travel_history)
            release(check, 'test_reference_invalidated', frame.time_s)
            check.phase = 'entry_turn'
            assert check.committed_staging is None
            assert not check._front_align(frame, run.pose, True).any()
            assert check.status == 'v4_reselect_lateral_staging_without_relocking'
            release_checked = True
        if p.terminal or p.stage != 3:
            break
        assert run.move(command, 'offset_entry')
        frame = next_view(p, run, renderer, 'offset_entry')
    final = trials[-1]
    result = dict(selected=selected,
        stage2_staging_error_m=float(np.linalg.norm(path[-1]-staged[:2])),
        terminal=p.terminal, outcome=p.status, stage3=trials,
        final_gap_m=final['range'].get('front_gap_m'),
        final_yaw_error_deg=math.degrees(final['arrival']['yaw_error_rad']) if final['arrival'].get('yaw_error_rad') is not None else None,
        final_image_center_error=final['image_center_error'],
        applied_stage3_forward_frames=sum(sample['applied'][0] > .005 for sample in trials),
        stage3_translation_m=float(np.linalg.norm(run.pose[:2]-approach_start[:2])),
        missing_current_depth_holds=True, released_staging_removes_offset_permission=release_checked,
        renderer_views=renderer.views, command_trace=run.rows)
    return result


def main():
    assert Path(navigation_core.__file__).is_relative_to(OUT / 'source')
    controls = validate_guards()
    print(json.dumps(controls), flush=True)
    result = blocked_run()
    receipt = dict(scope='Local kinematic feedback with fresh RTX RGB-D and original frozen obstacle map',
        physx_navigation_runs=0, practical_success_scored=False, controls=controls, blocked_case=result,
        old_config_sha256=hashlib.sha256((CASE/'derived_config.json').read_bytes()).hexdigest())
    probe.write(OUT / 'local_result.json', receipt)
    print(json.dumps({k:v for k,v in result.items() if k not in ('renderer_views','command_trace','stage3')}), flush=True)


if __name__ == '__main__':
    main()
