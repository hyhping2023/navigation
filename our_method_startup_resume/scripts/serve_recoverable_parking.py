"""Frozen v1 parking versus bounded recovery; same inputs and arrival rule."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import cv2
from scripts import serve_slam_handoff as base
from scripts.serve_staged_parking import Session as StagedSession
from rgbnav.recoverable_parking import RecoverableParkingMPC


class Session(StagedSession):
    def reset(self, mode, arrays):
        if mode not in ['staged_mpc', 'recoverable_mpc']:
            raise ValueError('Unexpected recovery comparison mode')
        response = super().reset('staged_mpc', arrays)
        self.recoverable = mode == 'recoverable_mpc'
        if self.recoverable:
            self.mpc = RecoverableParkingMPC()
        response.update(bounded_parking_recovery=self.recoverable,
                        stopping_target_radius_m=.02 if self.recoverable else 0.)
        return response

    def step(self, stamp, arrays):
        response = super().step(stamp, arrays)
        if self.recoverable:
            response['recovery_attempts'] = self.mpc.recovery_attempts
            mode = response['controller'].get('recovery_mode')
            if mode and not response['phase'].startswith('braking_after_'):
                response['phase'] = 'parking_'+mode
        return response


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--port', type=int, default=19920)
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
