"""Ablation service: original baseline, complete handoff, MPC and recovery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import time
import traceback
import uuid
import cv2
import numpy as np
from rgbnav.protocol import receive_packet, send_packet
from rgbnav.relative_pose import StationVision, goal_error
from rgbnav.terminal_refinement import StationScan, servo
from rgbnav.slam_handoff import HandoffSafety
from rgbnav.feasible_terminal import FeasibleTerminalMPC, RecoveryRoute
from scripts.serve_relative_refinement import Session as LegacySession

MODES = ['legacy_scan_servo', 'restored_servo', 'restored_mpc', 'recovery_mpc', 'visual_recovery_mpc']


class Session:
    def __init__(self, config):
        self.config = config

    def reset(self, mode, arrays):
        teaching = {key: value for key, value in arrays.items() if key in {'teaching_rgb', 'teaching_ranges_m'}}
        handoff = {key: value for key, value in arrays.items() if key.startswith('handoff_')}
        if mode not in MODES or len(teaching)+len(handoff) != len(arrays) or len(teaching) != 2:
            raise ValueError('Only declared references and controller-owned handoff arrays are allowed')
        self.mode = mode
        self.legacy = None
        if mode == 'legacy_scan_servo':
            self.legacy = LegacySession(self.config)
            return self.legacy.reset('scan_servo', teaching)
        images, scans = teaching['teaching_rgb'], teaching['teaching_ranges_m']
        if images.shape != (3, 480, 640, 3) or scans.shape != (3, 500):
            raise ValueError('Unexpected teaching shapes')
        self.scan = StationScan(self.config, scans[0])
        self.safety = HandoffSafety(self.config, handoff)
        self.vision = None
        if mode.startswith('visual'):
            poses = [np.zeros(3)]
            for ranges in scans[1:]:
                poses.append(StationScan(self.config, scans[0]).estimate(ranges)[0])
            self.vision = StationVision(self.config, images, poses)
        self.mpc = FeasibleTerminalMPC()
        self.recovery = RecoveryRoute(self.config)
        self.last, self.held, self.blocked_since = -1., None, None
        self.finished = None
        self.progress = []
        self.epoch = str(uuid.uuid4())
        return dict(ready=True, epoch=self.epoch, numeric_goal_pose_received=False,
            full_slam_handoff=True, historical_ray_views=len(self.safety.grid.ray_refinement.history),
            teaching=None if self.vision is None else self.vision.teaching)

    def step(self, stamp, arrays):
        if self.legacy is not None:
            result = self.legacy.step(stamp, arrays)
            result.update(phase='legacy_scan_servo', handoff_diagnosis={})
            return result
        if set(arrays) != {'rgb', 'lidar_ranges_m', 'wheel_vw', 'applied_vw'}:
            raise ValueError('Unexpected live sensor fields')
        if not np.isfinite(stamp) or stamp <= self.last:
            raise ValueError('Noncausal observation')
        self.last = stamp
        began = time.perf_counter()
        scan_pose, info = self.scan.estimate(arrays['lidar_ranges_m'])
        command, failure, terminal = np.zeros(2), None, False
        pose, error = None, None
        visual, gate, control, diagnosis = {}, {}, {}, {}
        phase = 'terminal'
        if self.finished is not None:
            phase = 'braking_after_'+self.finished
        elif scan_pose is None:
            failure = 'registration_failed'
        else:
            pose = scan_pose.copy()
            if self.vision is not None:
                pose, visual = self.vision.estimate(arrays['rgb'], scan_pose)
            # Anchor to the raw scan estimate so adding vision does not move
            # the taught goal's map transform at attachment time.
            if self.safety.map_from_station is None:
                self.safety.attach(scan_pose)
            points = self.scan.geometry(arrays['lidar_ranges_m'], pose, stamp).lidar_points
            self.safety.update(points, pose, stamp, info)
            checker = self.safety.checker()
            diagnosis = self.safety.diagnosis(pose)
            error = goal_error(pose)
            progress_cost = float(np.linalg.norm(error[:2])+.05*abs(error[2]))
            self.progress.append((stamp, progress_cost))
            self.progress = [(t, e) for t, e in self.progress if stamp-t <= 2.1]
            stagnant = (len(self.progress)>15 and stamp-self.progress[0][0]>=2.
                        and self.progress[0][1]-progress_cost < .002)
            near = np.linalg.norm(error[:2]) < .025 and abs(error[2]) < .045
            if np.linalg.norm(error[:2]) > .75 or abs(error[2]) > .85:
                failure = 'outside_refinement_capture_region'
            elif self.recovery.active:
                phase = 'predocking_recovery'
                command, control = self.recovery.command(pose, arrays['applied_vw'], stamp)
            elif not near:
                if self.mode == 'restored_servo':
                    command = servo(error)
                else:
                    command, control = self.mpc.command(pose, arrays['applied_vw'], stamp, checker)
            command, gate = self.safety.command(pose, arrays['applied_vw'], command, checker)
            blocked = (stagnant and not self.recovery.active) or not gate['passed'] or control.get('reason') in {
                'no_safe_terminal_plan', 'current_padded_footprint_blocked', 'predocking_route_deviation', 'predocking_recovery_timeout'}
            if blocked and not near:
                if self.blocked_since is None:
                    self.blocked_since = stamp
                if 'recovery' in self.mode and stamp-self.blocked_since >= .8-1e-8:
                    if self.recovery.plan(self.safety, pose, stamp):
                        phase = 'predocking_recovery_planned'
                        control['recovery_plan'] = self.recovery.info
                        self.blocked_since = None
                        self.progress = []
                    else:
                        failure = 'no_checked_recovery_route'
                        control['recovery_plan'] = self.recovery.info
                    command[:] = 0.
            else:
                self.blocked_since = None
            settled = near and abs(arrays['wheel_vw'][0]) < .01 and abs(arrays['wheel_vw'][1]) < .03
            if settled:
                if self.held is None:
                    self.held = stamp
                terminal = stamp-self.held >= .6-1e-8
            else:
                self.held = None
        if terminal or failure:
            command[:] = 0.
            self.finished = 'terminal' if terminal else failure
        return dict(command_vw=command.tolist(), terminal=bool(terminal), failure=failure,
            estimated_goal_error=None if error is None else error.tolist(),
            estimated_station_pose=None if pose is None else pose.tolist(),
            scan_pose=None if scan_pose is None else scan_pose.tolist(), registration=info,
            vision=visual, safety_gate=gate, controller=control, phase=phase,
            handoff_diagnosis=diagnosis, recovery_attempts=self.recovery.attempts,
            map_from_station=None if self.safety.map_from_station is None else self.safety.map_from_station.tolist(),
            latency_wall_s=time.perf_counter()-began, numeric_goal_pose_received=False, oracle_used_for_control=False,
            command_lease=dict(epoch=self.epoch, observation_time_s=stamp, valid_for_s=.2, command_vw=command.tolist()))


def serve(connection, config):
    session = Session(config)
    with connection:
        while True:
            try:
                request, arrays = receive_packet(connection)
            except (EOFError, OSError):
                return
            try:
                if request == {'op': 'health'} and not arrays:
                    result = dict(ready=True)
                elif set(request) == {'op', 'mode'} and request['op'] == 'reset':
                    result = session.reset(request['mode'], arrays)
                elif set(request) == {'op', 'time_s'} and request['op'] == 'step':
                    result = session.step(float(request['time_s']), arrays)
                else:
                    raise ValueError('Unexpected RPC metadata')
                send_packet(connection, result)
            except Exception as exc:
                traceback.print_exc()
                send_packet(connection, dict(error=str(exc)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--port', type=int, default=19870)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = json.loads((args.folder/'config.json').read_text())
    with socket.socket() as server, ThreadPoolExecutor(max_workers=3) as pool:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('127.0.0.1', args.port))
        server.listen(4)
        (args.folder/'service_ready.json').write_text(json.dumps(dict(port=args.port, ready=True)))
        while True:
            connection, _ = server.accept()
            pool.submit(serve, connection, config)
