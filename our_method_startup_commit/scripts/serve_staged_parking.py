"""Paired frozen prior MPC and committed-parking tracker, identical inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import cv2
from scripts import serve_slam_handoff as base
from rgbnav.staged_parking import StagedParkingMPC

OriginalSession = base.Session


class Session(OriginalSession):
    def reset(self, mode, arrays):
        if mode not in ['restored_mpc', 'staged_mpc']:
            raise ValueError('Unexpected parking comparison mode')
        response = super().reset('restored_mpc', arrays)
        if mode == 'staged_mpc':
            self.mpc = StagedParkingMPC()
        self.staged = mode == 'staged_mpc'
        response.update(committed_parking=self.staged, scoring_thresholds_changed=False)
        return response

    def step(self, stamp, arrays):
        result = super().step(stamp, arrays)
        control = result['controller']
        if self.staged and control.get('failed'):
            self.finished = result['failure'] = control['reason']
            result['command_vw'] = [0., 0.]
            result['command_lease']['command_vw'] = [0., 0.]
        if self.staged and 'stage_kind' in control:
            result['phase'] = 'parking_'+control['stage_kind']
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--port', type=int, default=19900)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config = json.loads((args.folder/'config.json').read_text())
    base.Session = Session
    with socket.socket() as server, ThreadPoolExecutor(max_workers=3) as pool:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(('127.0.0.1', args.port)); server.listen(4)
        (args.folder/'service_ready.json').write_text(json.dumps(dict(port=args.port, ready=True)))
        while True:
            connection, _ = server.accept()
            pool.submit(base.serve, connection, config)
