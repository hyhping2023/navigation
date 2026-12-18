"""CPU service for the fixed, paired station-refinement experiment."""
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
from rgbnav.terminal_refinement import StationScan, StationSafety, TerminalMPC, servo
from rgbnav.curvature_map import ArcChecker

MODES = ['r16_stop', 'scan_servo', 'visual_servo', 'visual_mpc']


class Session:
    def __init__(self, config):
        self.config = config

    def reset(self, mode, arrays):
        if mode not in MODES or set(arrays) != {'teaching_rgb', 'teaching_ranges_m'}:
            raise ValueError('Only measured teaching RGB/scans and a declared mode are allowed')
        images, scans = arrays['teaching_rgb'], arrays['teaching_ranges_m']
        if images.shape != (3, 480, 640, 3) or scans.shape != (3, 500):
            raise ValueError('Unexpected teaching shapes')
        self.mode = mode
        self.scan = StationScan(self.config, scans[0])
        poses = [np.zeros(3)]
        teaching_scans = []
        for ranges in scans[1:]:
            registration = StationScan(self.config, scans[0])
            pose, info = registration.estimate(ranges)
            poses.append(pose)
            teaching_scans.append(info)
        self.vision = StationVision(self.config, images, poses)
        self.safety = StationSafety(self.config, self.scan, scans[0])
        self.mpc = TerminalMPC()
        self.last = -1.
        self.held = None
        self.epoch = str(uuid.uuid4())
        return dict(ready=True, epoch=self.epoch, teaching=self.vision.teaching,
                    teaching_scan_registration=teaching_scans, numeric_goal_pose_received=False)

    def step(self, stamp, arrays):
        if set(arrays) != {'rgb', 'lidar_ranges_m', 'wheel_vw', 'applied_vw'}:
            raise ValueError('Unexpected sensor fields')
        if not np.isfinite(stamp) or stamp <= self.last:
            raise ValueError('Noncausal observation')
        self.last = stamp
        began = time.perf_counter()
        scan_pose, scan_info = self.scan.estimate(arrays['lidar_ranges_m'])
        command = np.zeros(2)
        failure, error, pose = None, None, None
        terminal = False
        visual_info, gate, control_info = {}, {}, {}
        if scan_pose is None:
            failure = 'registration_failed'
        else:
            pose = scan_pose.copy()
            if self.mode.startswith('visual'):
                pose, visual_info = self.vision.estimate(arrays['rgb'], scan_pose)
            error = goal_error(pose)
            near = np.linalg.norm(error[:2]) < .025 and abs(error[2]) < .045
            if np.linalg.norm(error[:2]) > .5 or abs(error[2]) > .85:
                failure = 'outside_refinement_capture_region'
            elif self.mode == 'r16_stop':
                terminal = stamp >= .8
            else:
                self.safety.update(arrays['lidar_ranges_m'], pose, stamp)
                if not near:
                    if self.mode == 'visual_mpc':
                        command, control_info = self.mpc.command(pose, arrays['applied_vw'], ArcChecker(self.safety.grid))
                    else:
                        command = servo(error)
                command, gate = self.safety.command(pose, arrays['applied_vw'], command)
                settled = near and abs(arrays['wheel_vw'][0]) < .01 and abs(arrays['wheel_vw'][1]) < .03
                if settled:
                    if self.held is None:
                        self.held = stamp
                    terminal = stamp-self.held >= .6-1e-8
                else:
                    self.held = None
        if terminal or failure:
            command[:] = 0.
        return dict(command_vw=command.tolist(), terminal=bool(terminal), failure=failure,
            estimated_goal_error=None if error is None else error.tolist(),
            estimated_station_pose=None if pose is None else pose.tolist(),
            scan_pose=None if scan_pose is None else scan_pose.tolist(),
            registration=scan_info, vision=visual_info, safety_gate=gate, controller=control_info,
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
    parser.add_argument('--port', type=int, default=19860)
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
