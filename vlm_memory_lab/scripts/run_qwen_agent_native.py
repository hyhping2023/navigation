"""Launch one bounded native attempt only after frozen preflight checks."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess

LAB=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--attempt',type=int,required=True);args=p.parse_args();run=args.run_dir.resolve()
    record=run/f'native_launch_attempt{args.attempt}.json'
    if record.exists():raise RuntimeError('Do not repeat a native attempt')
    gates={}
    for name,path in [('model_preflight','preflight/preflight.json'),('motor_gate','motion_gate/motion_gate.json'),('handoff','handoff_matched/handoff.json')]:
        data=json.loads((run/path).read_text())
        if not data['all_checks_passed']:raise RuntimeError(f'{name} failed')
        gates[name]=data['checks']
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    line=next(x for x in inventory.splitlines() if x.startswith('3,'))
    if int(line.split(',')[2])>256:raise RuntimeError('Requested simulation GPU 3 occupied')
    container_run='/workspace/navigation/vlm_memory_lab/runs/'+run.name
    command=['docker','exec','--user','ubuntu','--env','CUDA_VISIBLE_DEVICES=GPU-c233f62f-c0ae-194d-9d1a-052dd3885fdb',
        '--env','CUDA_DEVICE_ORDER=PCI_BUS_ID','--env','OMNI_KIT_ACCEPT_EULA=YES','team-gpu7',
        'bash','-c','source /home/ubuntu/isaaclab3-sim62.env; exec "$@"','qwen-agent',
        '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python','/workspace/navigation/vlm_memory_lab/scripts/check_qwen_agent_runtime.py',
        '--asset-manifest','/workspace/navigation/vlm_memory_lab/runs/m0_classroom_20261114_v2/asset_manifest.json',
        '--output-dir',container_run+f'/native_attempt{args.attempt}',
        '--solver-type','PGS','--setup-pose-json','/workspace/navigation/vlm_memory_lab/configs/nearfield_table_b_probe_v1.json',
        '--queue-dir',container_run+'/queue','--kit_args','--/renderer/activeGpu=3 --/renderer/multiGpu/enabled=false --/renderer/multiGpu/maxGpuCount=1']
    data={'created_utc':datetime.now(timezone.utc).isoformat(),'gates':gates,'gpu_inventory':inventory,'command':command,'status':'launching'}
    record.write_text(json.dumps(data,indent=2)+'\n')
    with (run/f'native_attempt{args.attempt}.log').open('x') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    data.update(exit_code=result.returncode,status='completed')
    record.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({'attempt':args.attempt,'exit_code':result.returncode}))
    return result.returncode


if __name__=='__main__':raise SystemExit(main())
