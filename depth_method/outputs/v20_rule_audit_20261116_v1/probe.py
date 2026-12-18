"""Read-only controller component probes. No navigation, model or simulator calls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import copy
import hashlib
import json
import math
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v20'
sys.path[:0] = [str(CANDIDATE/'source/depth_method'), str(CANDIDATE/'source/our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.edge_recovery_policy import EdgeRecoveryPolicy
from rgbd_v4.edge_reference import fit_front_edges
from rgbd_v4.surface_edge import SurfaceEdgeReference
from rgbd_v3.trajectory import path_clear


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame(sequence=1, stamp=100.):
    return SimpleNamespace(sequence=sequence, time_s=stamp)


def policy():
    config = load_nav3d(CANDIDATE/'source/depth_method/config/femto_depth_v4_target_centered_v20.json')
    p = EdgeRecoveryPolicy(config, 'board')
    p.stage = 2
    p.phase = 'transit'
    p.grid.time = 100.
    p.grid.current_pose = np.zeros(3)
    p.grid.stable_free_at.fill(10.)
    p.grid.local_free_at.fill(-np.inf)
    p.grid.occupied.fill(False)
    p.checker.anchor = None
    p.odometry.stationary_rotation = False
    p.grid.revision += 1
    return p


def occupy(p, x, y):
    ij = p.grid.cells(np.array([[x, y]]))[0]
    p.grid.occupied[ij[0], ij[1], 0] = True
    p.grid.revision += 1


def budget_probe():
    p = policy()
    try:
        occupy(p, .16, .41)
        assert not p._refresh_circle().clear(np.zeros(3))
        # Isolate the inherited cropped-view branch, with the real native gate.
        p.target.fix = {'sequence': 0, 'time_s': 99.}
        p.target.bearing_yaw = lambda: .3
        p._waiting_for_pivot_reference = lambda command: False
        nonzero = 0
        events = []
        for i in range(94):
            stamp = 100. + .1*i
            p.grid.time = stamp
            p.target.latest_observation = dict(sequence=i+1, time_s=stamp,
                complete_view=False, metric_ready=False,
                crop=dict(left=True, right=False, top=False, bottom=False))
            previous = p.recovery.attempts
            cmd = p._observe_current_view(frame(i+1, stamp), np.zeros(3), True)
            nonzero += int(cmd is not None and bool(np.any(cmd)))
            if previous != p.recovery.attempts:
                events.append(dict(time_s=stamp, attempts=p.recovery.attempts, status=p.status))
        cropped = dict(attempts=p.recovery.attempts, nonzero_commands=nonzero,
            events=events, gate_accepts_turn=p._gate(np.zeros(3), np.array([0., .2])),
            scope='Cropped-view component on synthetic measured map; outer task timeout not executed.')
        assert cropped['attempts'] == 3 and nonzero == 0 and not cropped['gate_accepts_turn']
    finally:
        p.shutdown()
    p = policy()
    try:
        p.recovery.reject('probe', 99., np.zeros(3), None, {})
        assert p._gate(np.zeros(3), np.array([0., .2]))
        p._waiting_for_pivot_reference = lambda command: True
        commands = []
        for i in range(32):
            stamp = 100. + .1*i
            p.grid.time = stamp
            cmd = p._reobserve(frame(i+1, stamp), np.zeros(3), True)
            commands.append(None if cmd is None else cmd.tolist())
        pivot = dict(attempts=p.recovery.attempts, nonzero_commands=sum(bool(np.any(c)) for c in commands if c is not None),
            status=p.status, scope='Valid native motion certificate, injected unavailable localization pivot reference.')
        assert pivot['attempts'] == 1 and pivot['nonzero_commands'] == 0
    finally:
        p.shutdown()
    return dict(cropped=cropped, pivot=pivot)


def endpoint_probe():
    p = policy()
    try:
        occupy(p, .16, .41)
        occupy(p, -.65, .025)
        pose = np.zeros(3)
        circle = p._refresh_circle()
        lengths = [-.24, -.12, .24]
        options = []
        for length in lengths:
            endpoint = np.array([length, 0., 0.])
            options.append(dict(displacement_m=length,
                endpoint_circle_clear=circle.clear(endpoint, p.op['target_endpoint_tolerance_m']),
                padded_body_path_clear=path_clear(p.checker, np.array([pose, endpoint]))))
        actual = p._select_body_recovery(frame(), pose)
        assert not actual
        short = options[1]
        assert short['endpoint_circle_clear'] and short['padded_body_path_clear']
        # Supply the shorter proposal to the unchanged execution/gate machinery.
        path = np.array([[0., 0.], [-.12, 0.]])
        p._body_recovery = dict(path=path, origin=pose.copy(), direction=-1,
            started_s=100., issued=False, geometry_epoch=p.grid.geometry_epoch,
            correction_revision=p.odometry.correction_revision)
        p.transit_path = path
        p.transit_role = 'body_recovery'
        p._signed_path = path
        p._reverse_route = True
        p._lease_cache = None
        cmd = p._follow_body_recovery(frame(), pose, True)
        certificate = p._gate(pose, cmd)
        assert cmd[0] == -.03 and certificate
        return dict(current_circle_clear=circle.clear(pose), candidates=options,
            actual_selector_found_path=actual, injected_short_proposal_command=cmd.tolist(),
            same_native_body_and_all_early_brakes_passed=certificate,
            scope='Synthetic map and proposal comparison; no motion executed; no threshold relaxed.')
    finally:
        p.shutdown()


def local_reference_probe():
    p = policy()
    try:
        p.odometry.source_pose = lambda anchor, pose: pose
        target = np.array([1., 0., .85])
        def model(self, f, pose, target, previous):
            yaw = getattr(f, 'yaw', 0.)
            n = -np.array([math.cos(yaw), math.sin(yaw)])
            return [dict(point=np.array([1., 0.]), normal=n,
                tangent=np.array([-n[1], n[0]]), yaw=yaw, span_m=.6,
                residual_m=.002, height_m=.85, points=100)]
        with patch.object(SurfaceEdgeReference, 'models', model):
            p.edge.update(frame(1, 1.), np.zeros(3), target)
            p.edge.update(frame(2, 1.3), np.zeros(3), target)
            for sequence, stamp in [(3, 100.), (4, 100.2)]:
                f = frame(sequence, stamp)
                f.yaw = .3
                p.local_edge.observe(f, np.zeros(3), target, True)
        assert p.local_edge.ready(100.2)
        p.stage = 3
        p.phase = 'entry_turn'
        p._local_stamp = 100.2
        p.target = SimpleNamespace(region={}, fix=dict(sequence=4, time_s=100.2), local_reference=None,
            live=lambda pose, stamp: dict(valid=True, center_error=.2))
        gap = dict(valid=True, associated_with_target=True, front_gap_m=.4)
        with patch('rgbd_v4.operable.measured_gap', return_value=gap):
            cmd = p._align(frame(5, 100.2), np.array([0., 0., .3]), True)
        result = dict(status=p.status, stage=p.stage, command=cmd.tolist(),
            local_yaw_rad=p.local_edge.reference.current()['yaw'],
            retained_planning_yaw_rad=p.edge.current()['yaw'],
            scope='Synthetic edge measurements; real stopped-pair and alignment state transition; injected valid target/gap.')
        assert result['stage'] == 2 and abs(result['retained_planning_yaw_rad']) < 1e-10
        assert abs(result['local_yaw_rad'] - .3) < 1e-10
        return result
    finally:
        p.shutdown()


def circle_probe():
    p = policy()
    try:
        occupy(p, .16, .41)
        p.stage = 3
        p.phase = 'entry_turn'
        command = np.array([0., .03])
        native = p.checker.certify_native_lease(np.zeros(3), np.zeros(2), command)
        final = p._gate(np.zeros(3), command)
        assert native and not final
        return dict(command=command.tolist(), full_body_and_early_brakes=native,
            final_gate=final, current_circle_clear=p._refresh_circle().clear(np.zeros(3)),
            scope='Synthetic map, unchanged stage-3 entry-turn checks. Conservative rejection, not a safety bypass.')
    finally:
        p.shutdown()


def edge_identity_probe():
    p = policy()
    try:
        def panel(center, yaw, width, height, nx, nz):
            tangent = np.array([-math.sin(yaw), math.cos(yaw)])
            along, z = np.meshgrid(np.linspace(-width/2, width/2, nx),
                np.linspace(height[0], height[1], nz))
            xy = np.asarray(center)[None, :] + along.ravel()[:, None]*tangent
            return np.column_stack([xy, z.ravel()])
        # Both surfaces are vertical, so the v20 horizontal-surface filter
        # cannot establish semantic membership of either panel.
        own = panel([.85, 0.], 0., .32, (.81, .89), 24, 8)
        nearby = panel([.8, .25], math.radians(30.), .7, (.65, 1.05), 50, 24)
        target = [1., 0., .85]
        baseline = fit_front_edges(own, target, [0., 0.], p.op)
        mixed = fit_front_edges(np.vstack([own, nearby]), target, [0., 0.], p.op)
        return dict(own_surface_only_yaw_deg=math.degrees(baseline[0]['yaw']),
            with_nearby_vertical_surface_yaw_deg=math.degrees(mixed[0]['yaw']),
            candidates=[dict(yaw_deg=math.degrees(m['yaw']), score=m['score'], points=m['points']) for m in mixed],
            scope='Synthetic vertical point clouds passed to actual fitter; demonstrates geometric ambiguity, not a recorded semantic failure.')
    finally:
        p.shutdown()


def main():
    manifest = json.loads((CANDIDATE/'source_sha256.json').read_text())
    before = {name: sha(CANDIDATE/'source'/name) for name in manifest}
    assert before == manifest
    results = dict(candidate='v20', scope='Offline component audit only', new_navigation_runs=0,
        model_calls=0, recovery_budget=budget_probe(), fixed_endpoint=endpoint_probe(),
        local_planning_reference=local_reference_probe(), edge_identity=edge_identity_probe(),
        circle_veto=circle_probe())
    after = {name: sha(CANDIDATE/'source'/name) for name in manifest}
    assert before == after
    results['candidate_sources_unchanged'] = len(manifest)
    results['source_manifest_sha256'] = sha(CANDIDATE/'source_sha256.json')
    results['probe_sha256'] = sha(Path(__file__))
    (OUT/'evidence.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
