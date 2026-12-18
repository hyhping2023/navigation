"""External camera-only navigation worker; independent of the Isaac process."""
import argparse
from pathlib import Path
import sys
import json
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True)
    folder=parser.parse_args().folder;began=time.perf_counter()
    def phase(name,**values):
        path=folder/'startup_phases.json'
        path.write_text(json.dumps(dict(phase=name,elapsed_s=time.perf_counter()-began,**values))+'\n')
    phase('bootstrap_started')
    from rgbd_v2.worker_bootstrap import install
    receipt=install(ROOT);phase('lease_dependency_isolated',lease_dependency=receipt)
    from rgbd_v2.service import serve
    phase('policy_imports_complete',lease_dependency=receipt)
    serve(folder)
