"""Paired point-target / stopping-set MPC; all other v2 code is retained."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import cv2
from scripts import serve_slam_handoff as base
from rgbnav.admissible_terminal import AdmissibleTerminalMPC

OriginalSession = base.Session


class Session(OriginalSession):
    def reset(self, mode, arrays):
        if mode not in ['restored_mpc', 'region_mpc']:
            raise ValueError('Unexpected stopping-set comparison mode')
        response = super().reset('restored_mpc', arrays)
        if mode == 'region_mpc':
            self.mpc = AdmissibleTerminalMPC()
        response.update(stopping_set_planning=mode=='region_mpc',scoring_thresholds_changed=False)
        return response


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--port',type=int,default=19880);args=parser.parse_args()
    cv2.setNumThreads(1);config=json.loads((args.folder/'config.json').read_text())
    base.Session=Session
    with socket.socket() as server,ThreadPoolExecutor(max_workers=3) as pool:
        server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        server.bind(('127.0.0.1',args.port));server.listen(4)
        (args.folder/'service_ready.json').write_text(json.dumps(dict(port=args.port,ready=True)))
        while True:
            connection,_=server.accept();pool.submit(base.serve,connection,config)
