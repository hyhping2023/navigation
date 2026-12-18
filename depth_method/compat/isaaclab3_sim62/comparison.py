"""Two additional case03 closed loops, sharing the already running semantic worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    assert json.loads((out/'preflight/native_preflight.json').read_text())['passed']
    original=json.loads((out/'runs/kitchen20_03/run_config.json').read_text())
    def run(item):
        backend,gpu=item;folder=out/'comparison_closed_loop'/backend/'kitchen20_03';folder.mkdir(parents=True,exist_ok=False)
        job=dict(original,renderer=backend,gpu=gpu);(folder/'run_config.json').write_text(json.dumps(job,indent=2)+'\n')
        (folder/'source_snapshot').symlink_to('../../../frozen_source',target_is_directory=True)
        # The frozen worker only scans current RGB requests in immediate child folders.
        (out/'runs'/('zz_comparison_bodyv2_'+backend)).symlink_to(folder,target_is_directory=True)
        internal='/workspace/navigation/'+str(folder.relative_to(ROOT))
        command=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',
            '/workspace/navigation/depth_method/compat/isaaclab3_sim62/entry.py','--output',internal,
            '--device','cuda:0','--kit_args='+f'--/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/plugins/omni.tbb.globalcontrol/maxThreadCount=4']
        began=time.monotonic()
        with (folder/'isaac.log').open('w') as log:
            proc=subprocess.Popen(['docker','exec','--user','ubuntu','-e',f'CUDA_VISIBLE_DEVICES={gpu}',
                '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','team-gpu7','bash','-c',
                'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(command)],stdout=log,stderr=subprocess.STDOUT)
            code=proc.wait()
        record=dict(backend=backend,gpu=gpu,returncode=code,wall_s=time.monotonic()-began,
            result_exists=(folder/'result.json').exists(),automatic_retries=0)
        (folder/'comparison_launch_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,[('newton_warp',5),('ovrtx',6)]))


if __name__=='__main__':main()
