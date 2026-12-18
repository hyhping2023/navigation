"""Test a nearest safe offset on the original map, with a kinematic receiver and new RTX endpoint frames."""

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CASE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_white_mini_fridge_20261118_v1/runs/kitchen20_12'
sys.path[:0] = [str(CASE / 'source_snapshot' / part) for part in ('depth_method', 'our_method')]

from femto_dev.navigation import NativeFrame
from femto_dev.stage2_receiver import Nav3DReceiver
from rgbd_v3.incremental_map import IncrementalRayMap
from rgbd_v3.transit_clearance import margin
from rgbd_v3.transit_following import speed_cap
from rgbd_v4.approach import straight_entry
from rgbd_v4.endpoint_staging import centered_lateral
from rgbd_v4.navigation_core import NavigationPolicy
from rgbd_v4.navigation_checker import ViewReverseChecker
from rgbd_v4.navigation_diagnostics import read_decisions
from rgbd_v4.route_memory import route_proof
from rgbd_v4.staging_plan import commit
from rgbdnav.planning import advance, wrap


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


class UncorrectedGraph:
    """The original checkpoint has no graph corrections. Pose feedback is kinematic."""

    anchor_id = 0
    correction_revision = 0
    navigation_pivot_diagnostic = {'enabled': True}

    def source_pose(self, anchor, pose):
        return pose


class SnapshotGrid(IncrementalRayMap):
    """Original occupied/free cells, held fixed for this local test."""

    def __init__(self, config, odometry):
        super().__init__(config, odometry)
        with np.load(CASE / 'maps/001695.npz') as source:
            assert np.array_equal(self.origin, source['origin']) and self.resolution == source['resolution']
            self.observed_free = source['single_free'][:, :, None]
            self.occupied = source['single_occupied'][:, :, None]
            self.hit_z = source['single_obstacle_height_m']
            self.time = float(source['time_s'])
            self.revision = int(source['map_revision'])
            self.geometry_epoch = int(source['geometry_epoch'])
            self.checkpoint_prior = source['prior_anchor']

    def free_voxels(self):
        return self.observed_free

    def qualify_coarse(self, indices, evaluation_time_s=None, evaluation_budget_m=None):
        return self.observed_free[tuple(np.asarray(indices).T)]


def archived_frame(sequence):
    rgb = np.asarray(Image.open(CASE / 'rgb' / f'{sequence:06d}.png').convert('RGB'))
    depth = np.load(CASE / 'depth_f32' / f'{sequence:06d}.npy')
    stamp = sequence / 10
    return NativeFrame(rgb, depth, stamp, stamp, stamp, sequence)


def setup():
    config = json.loads((CASE / 'derived_config.json').read_text())
    rows = {r['observation_sequence']: r for r in read_decisions(CASE / 'decisions.jsonl')
            if r['observation_sequence'] in (1525, 1530, 1695, 1696, 1697)}
    assert all(r['slam']['correction_revision'] == 0 and r['slam']['map_from_odom'] == [0., 0., 0.] for r in rows.values())
    p = NavigationPolicy(config, 'fridge')
    graph = UncorrectedGraph()
    p.odometry = p.target.odometry = graph
    p.grid = SnapshotGrid(config, graph)
    p.checker = ViewReverseChecker(p.grid, p.settings['depth_v2'])
    p.checker.anchor = p.grid.checkpoint_prior.copy()
    p.stage, p.phase, p.leg = 2, 'transit', 2
    p._initialize_goal()
    p.target.view_refresh_allowed_since_s = 152.4
    for sequence in (1525, 1530):
        with np.load(CASE / 'inference' / f'{sequence:06d}.response.npz') as source:
            detections = [dict(mask=mask, score=float(score)) for mask, score in zip(source['masks'], source['scores'])]
        changed = p.target.update_native(archived_frame(sequence), np.asarray(rows[sequence]['estimated_pose_se2']), detections)
        assert changed == (sequence == 1530)
    assert len(p.target.confirmed_surface['points']) == 517
    p.transfer_state, p.transfer_observe_since, p.transfer_started_s = 'observe', 169.4, 169.4
    p.transfer_source = dict(p.target.source, sequence=1530, time_s=153.0)
    for sequence in (1695, 1696, 1697):
        p._front_update_semantics(archived_frame(sequence), np.asarray(rows[sequence]['estimated_pose_se2']))
    assert p.transfer_state == 'complete' and p.target.depth_control
    recorded = rows[1697]['v4']['workarea_edge']
    edge = p.edge.current()
    assert edge['sequence'] == 1697 and abs(edge['yaw'] - recorded['yaw']) < 1e-8
    np.testing.assert_allclose(edge['point'], recorded['point'], atol=1e-8)
    return p, np.asarray(rows[1697]['estimated_pose_se2'])


def select(p, pose):
    target = p.target.latest_center(); edge = p.edge.current()
    normal, tangent, yaw = edge['normal'], edge['tangent'], edge['yaw']
    front = max(b['center'][0] + b['size'][0] / 2 for b in p.config['robot']['collision_boxes_base'])
    reference = target[:2] + ((edge['point'] - target[:2]) @ normal) * normal
    desired = p.v4['desired_gap_m']
    end = reference + normal * (front + desired)
    end = end + tangent * centered_lateral(target, end, yaw, tangent, p.target.rgb_from_base)
    tol = p.op['target_endpoint_tolerance_m']
    search_step = p.grid.resolution / 10
    gaps = (.40, .45, .50)
    routes = p._planning_circle()
    evaluated = 0
    for offset in np.arange(0., .3 + search_step / 2, search_step):
        choices = [(sign * offset, gap, end + (gap - desired) * normal + sign * offset * tangent)
                   for sign in (-1, 1) for gap in gaps]
        for signed, gap, point in sorted(choices, key=lambda entry: np.linalg.norm(entry[2] - pose[:2])):
            evaluated += 1
            # Retain the original planning circle, and allow the existing finite endpoint tolerance.
            if not routes.clear(point, tol):
                continue
            path = routes.plan(pose, point)
            if not route_proof(p.reserved_routes, path):
                continue
            permit = dict(lateral_offset_m=float(signed), chosen_gap_parameter_m=gap,
                point=point.tolist(), yaw_rad=float(yaw), route=path.tolist(),
                endpoint_margin_m=margin(p.reserved_routes.buffered, point), endpoint_tolerance_m=tol,
                normal_point=(point - signed * tangent).tolist(), centered_final=end.tolist(),
                route_radius_m=p.reserved_routes.radius, resolution_m=search_step, evaluated=evaluated)
            return permit, path
    raise RuntimeError('No nearby endpoint with the original planning radius')


class KinematicRun:
    def __init__(self, policy, pose):
        self.p = policy
        self.pose = pose.copy()
        self.config = policy.config
        self.receiver = Nav3DReceiver(self.config, policy.epoch)
        self.applied = np.zeros(2)
        self.sequence = 1697
        self.rows = []

    @property
    def stamp(self):
        return self.sequence / 10

    def move(self, command, phase):
        p = self.p
        command = np.asarray(command)
        valid = not command.any() or p._gate(self.pose, command)
        row = dict(sequence=self.sequence, phase=phase, pose=self.pose.tolist(),
                    requested=command.tolist(), feedback=self.applied.tolist(), native_brakes_certified=bool(valid),
                    status=p.status)
        if not valid:
            row['rejected_by'] = p.transit_clearance_diagnostic
        self.rows.append(row)
        revision = p.settings['revision']
        packet = dict(method_revision=revision, policy_revision=revision, epoch=p.epoch,
            observation_sequence=self.sequence, observation_time_s=self.stamp, stage=p.stage,
            command_vw=(command if valid else np.zeros(2)).tolist(), lidar_used=False, oracle_used=False,
            clock_id='local_monotonic', valid_for_s=self.config['execution']['command_lease_s'])
        assert self.receiver.offer(packet, self.stamp)
        hz = self.config['execution']['control_hz']
        for tick in range(hz // 10):
            self.applied = self.receiver.tick(self.stamp + tick / hz, *self.applied)
            self.pose = advance(self.pose, self.applied, 1 / hz)
            assert p.checker.assess(self.pose)['valid']
        self.sequence += 1
        p.current_applied = self.applied
        return valid

    def transit(self, path):
        p = self.p
        p.transit_path = path
        p.transit_role = 'target'
        while self.sequence < 1697 + 10 * p.op['next_goal_scan_max_s']:
            speed = speed_cap(margin(p._refresh_circle(), self.pose), p.v3['transit_speed_m_s'], p.v3['clearance_following'])
            command, done = p._transit_command(self.pose, path, speed,
                endpoint_tolerance=p.op['target_endpoint_tolerance_m'], lookahead=.2)
            if done and np.max(abs(self.applied)) <= .005:
                return True
            if not self.move(command, 'transit'):
                return False
        return False


def planar(pose, z):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0., 0.], [-s, c, 0., 0.], [0., 0., 1., 0.], [x, y, z, 1.]])


class Renderer:
    def __init__(self, origin):
        with (CASE / 'camera_states_eval_only.jsonl').open() as stream:
            self.reference = next(json.loads(line) for i, line in enumerate(stream) if i == 1697)
        self.base = np.asarray(self.reference['bodies']['/World/L1Air/DemoPhysics/Base'])
        world_yaw = math.atan2(self.base[0, 1], self.base[0, 0])
        self.alignment = np.linalg.inv(planar(origin, 0.)) @ planar([*self.base[3, :2], world_yaw], self.base[3, 2])
        self.directory = OUT / 'rtx'
        self.views = []

    def capture(self, sequence, pose, label):
        stamp = sequence / 10
        delta = np.linalg.inv(self.base) @ (planar(pose, 0.) @ self.alignment)
        cameras = {name: dict(item, matrix=(np.asarray(item['matrix']) @ delta).tolist())
                   for name, item in self.reference['cameras'].items()}
        bodies = {name: (np.asarray(matrix) @ delta).tolist() for name, matrix in self.reference['bodies'].items()}
        stem = f'local_{len(self.views):04d}'
        d = self.directory
        request = dict(sequence=sequence, time_s=stamp, cameras=cameras, bodies=bodies)
        request_path = d / f'{stem}.request.json'
        if request_path.exists():
            assert json.loads(request_path.read_text()) == request, 'Recorded RTX frame belongs to a different pose'
        else:
            write(request_path, request)
        response = d / f'{stem}.response.npz'
        deadline = time.monotonic() + 60
        while not response.exists():
            error = d / f'{stem}.error.json'
            if error.exists():
                raise RuntimeError(error.read_text())
            if time.monotonic() > deadline:
                raise TimeoutError(stem)
            time.sleep(.025)
        transformation = json.loads((d / f'{stem}.pose_audit.json').read_text())
        assert transformation['passed'] and transformation['checked_descendants'] == 138
        with np.load(response) as arrays:
            rgb, depth = arrays['rgb'], arrays['depth']
        image_path = d / f'{stem}.png'
        if not image_path.exists():
            Image.fromarray(rgb).save(image_path)
        self.views.append(dict(stem=stem, label=label, sequence=sequence, pose=pose.tolist(),
                               renderer_transform_checked=True))
        return NativeFrame(rgb, depth, stamp, stamp, stamp, sequence)


def finish_probe(p, run, renderer, selected):
    p.transit_path = None
    p.transit_role = None
    p.staging_orientation = dict(started_s=run.stamp, observe_since_s=None)
    target_yaw = selected['yaw_rad']
    # The original orientation step uses a fresh observation. During the pure
    # turn, get new calibrated depth at every evaluated heading.
    for _ in range(int(10 * p.op['staging_observe_s']) + 10):
        frame = renderer.capture(run.sequence, run.pose, 'face_front')
        p._front_update_semantics(frame, run.pose)
        stopped = bool(np.max(abs(run.applied)) <= .005)
        command = p._orient_staging(frame, run.pose, stopped)
        if p.stage == 3:
            break
        if not run.move(command, 'orient'):
            return dict(reached_stage3=False, status=p.status)
    else:
        return dict(reached_stage3=False, status=p.status, edge=p.local_edge.last,
                    depth_support=p.target.depth_witness)
    heading_error = abs(wrap(target_yaw - run.pose[2]))
    handover = dict(frame_sequence=frame.sequence, pose=run.pose.tolist(),
                    front_heading_error_deg=math.degrees(heading_error))
    trials = []
    for _ in range(int(10 * p.v4['local_wait_s']) + 10):
        stopped = bool(np.max(abs(run.applied)) <= .005)
        command = p._front_align(frame, run.pose, stopped)
        trials.append(dict(sequence=frame.sequence, pose=run.pose.tolist(), stopped=stopped,
            status=p.status, stage=p.stage, requested=command.tolist(),
            center_error=p.live_target.get('center_error'), measured_range=p.range_result,
            heading_error_deg=math.degrees(abs(wrap(target_yaw - run.pose[2]))),
            image_centering_turn_deg=math.degrees(p.live_target.get('centering_yaw_error_rad', 0.)),
            depth_support=p.target.depth_witness, arrival=p.arrival_result))
        if p.stage != 3 or p.terminal:
            break
        if not run.move(command, 'stage3'):
            break
        frame = renderer.capture(run.sequence, run.pose, 'stage3')
        p._front_update_semantics(frame, run.pose)
    departure = trials[-1]
    entry = None
    if p.stage == 2 and departure['measured_range'].get('valid'):
        length = max(0., departure['measured_range']['front_gap_m'] - p.v4['desired_gap_m'])
        route = straight_entry(p.checker, run.pose, length, p.v4['maximum_local_entry_m'], p.v3['entry_tracking_margin_m'])
        entry = dict(length_m=length, original_rectangular_sweep_passed=route is not None, issued_to_receiver=False)
        # Adopt the controller's zero output on hand-back, then settle the
        # previously applied turn under its already checked early brakes.
        for _ in range(10):
            run.move(np.zeros(2), 'brake_after_handover')
            if np.max(abs(run.applied)) <= .005:
                break
    return dict(reached_stage3=True, handover=handover, trials=trials,
        forward_frames=sum(row['requested'][0] > 0 for row in run.rows if row['phase'] == 'stage3'),
        rotation_frames=sum(abs(row['requested'][1]) > 0 for row in run.rows if row['phase'] == 'stage3'),
        next_stage=p.stage, next_status=p.status, straight_entry_geometry_probe=entry,
        stopped_feedback_after_hand_back=bool(np.max(abs(run.applied)) <= .005))


def main():
    p, origin = setup()
    selected, path = select(p, origin)
    print(json.dumps({'selected': selected}), flush=True)
    renderer = Renderer(origin)
    frame = archived_frame(1697)
    commit(p, frame, origin, path[-1], np.asarray(selected['centered_final']), selected['yaw_rad'], {})
    run = KinematicRun(p, origin)
    reached = run.transit(path)
    distance = float(np.linalg.norm(path[-1] - run.pose[:2]))
    stage3 = finish_probe(p, run, renderer, selected) if reached else None
    result = dict(scope='Original map, original motion certification, kinematic receiver feedback and fresh RTX poses',
        physics_navigation_runs=0, map_fixed=True, authorization_limits_changed=False, selected=selected,
        kinematic_staging_reached=reached, staging_endpoint_error_m=distance, stage3=stage3,
        rendered_views=renderer.views, command_trace=run.rows)
    write(OUT / 'local_result.json', result)
    print(json.dumps({key: value for key, value in result.items() if key not in ('command_trace', 'rendered_views')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
