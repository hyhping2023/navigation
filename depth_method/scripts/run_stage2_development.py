"""Freeze and run a targeted stage-2 development regression, preserving full36."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_stage2_20261030_preflight_v1'
ROUND=ROOT/'depth_method/outputs/femto_stage2_native_20261030_v1'
CASES=['door_cold_start_05','station_transfer_continuous_session_05',
       'workarea_random_cold_start_05','workarea_random_cold_start_06']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    PRE.mkdir(parents=True,exist_ok=False)
    original=ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/setup_manifest.json'
    manifest=read(original);selected=[next(x for x in manifest['cases'] if x['id']==name) for name in CASES]
    (PRE/'setup_manifest.json').write_text(json.dumps(dict(manifest,cases=selected),ensure_ascii=False,indent=2)+'\n')
    protected=read(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    paths=list((ROOT/'depth_method/femto_dev').glob('*.py'))+list((ROOT/'depth_method/evaluation').glob('*.py'))
    paths+=list((ROOT/'depth_method/rgbdnav').glob('*.py'))+list((ROOT/'depth_method/config').glob('*.json'))
    paths+=list((ROOT/'depth_method/assets').glob('femto_nominal_self_depth.*'))
    paths += [ROOT/'our_method'/name for name in protected['frozen_runtime_source_sha256']]
    scripts=['run_stage2_development.py','launch_femto_stage2.py','run_femto_stage2_native.py',
             'serve_femto_three_stage_semantics.py','replay_stage2_leases.py']
    paths += [ROOT/'depth_method/scripts'/name for name in scripts]
    hashes={}
    for path in sorted(set(paths)):
        relative=path.relative_to(ROOT);dest=PRE/'frozen_source'/relative
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);hashes[str(relative)]=sha(path)
    # Existing external SAM assets are resources, never a source of map/pose/GT.
    for source,dest in [(ROOT/'our_method/third_party/sam3',PRE/'frozen_source/our_method/third_party/sam3'),
                        (ROOT/'our_method/rgbnav/weights',PRE/'frozen_source/our_method/rgbnav/weights')]:
        dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(source,target_is_directory=True)
    (PRE/'frozen_source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    shutil.copy2(ROOT/'depth_method/outputs/stage2_tests_20261030_v1.xml',PRE/'engineering_tests.xml')
    experiment=dict(experiment='rgbd-stage2-v1',cases=CASES,case_count=len(CASES),
        original_cases_unchanged=True,original_manifest_sha256=sha(original),
        sensor='single_fixed_nominal_Femto_RGBD; arms_retained',lidar=False,imu=False,
        wheel_localization=False,GT_policy_input=False,prior_radius_m=.5,prior_anchor_rolls=False,
        unknown_is_free=False,reverse_stages_2_3=False,map_evidence_cleared_for_recovery=False,
        SLAM_backend_replaced=False,stage3_scoring_unchanged=True,auto_policy_retries=0,
        sources_frozen_before_navigation=True,depth_recording='exact_live_float32_plus_legacy_mm',
        native_output=str(ROUND.relative_to(ROOT)),preflight=str(PRE.relative_to(ROOT)),
        native_seconds_limit=120,stopped_same_status_limit_s=8,not_independent_heldout=True,
        entry='depth_method/scripts/run_stage2_development.py',
        project_references=[
            'https://github.com/introlab/rtabmap_ros',
            'https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox',
            'https://docs.nav2.org/jazzy/getting_started/nav2_behavior_trees/trees/nav_to_pose_recovery/',
            'https://github.com/ethz-asl/nbvplanner'])
    (PRE/'experiment.json').write_text(json.dumps(experiment,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'depth_method/stage2_experiment.json').write_text(json.dumps(experiment,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'prepared':str(PRE),'frozen_files':len(hashes),'cases':CASES}),flush=True)


def run():
    if ROUND.exists():
        raise ValueError('Use a new output directory; no automatic task retries')
    hashes=read(PRE/'frozen_source_sha256.json')
    if any(sha(PRE/'frozen_source'/name)!=value for name,value in hashes.items()):
        raise ValueError('Frozen source integrity failure')
    ROUND.mkdir()
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    service_log=(ROUND/'semantic_worker.log').open('w')
    service=subprocess.Popen([str(ROOT/'our_method/.venv/bin/python'),str(PRE/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),
        '--round',str(ROUND),'--gpu','7'],env=env,stdout=service_log,stderr=subprocess.STDOUT,start_new_session=True)
    (ROUND/'semantic_service_launch.json').write_text(json.dumps({'pid':service.pid,'gpu':7},indent=2))
    started=time.monotonic()
    while not (ROUND/'semantic_worker_0_ready.json').exists():
        if service.poll() is not None:
            raise RuntimeError('SAM service failed before policy startup; see preserved service log')
        if time.monotonic()-started>240:
            raise TimeoutError('SAM readiness timeout')
        time.sleep(1.)
    def worker(item):
        name,gpu=item;out=ROUND/name;began=time.monotonic()
        command=['env','FEMTO_WORKSPACE='+str(ROOT),'/tmp/kitchen-nav-tools/bin/python',
            str(PRE/'frozen_source/depth_method/scripts/launch_femto_stage2.py'),
            '--output',str(out),'--cases',str(PRE/'setup_manifest.json'),'--case-id',name,
            '--gpu',str(gpu),'--duration','120','--detector']
        result=subprocess.run(['ssh','-o','BatchMode=yes','fyp',shlex.join(command)],capture_output=True,text=True,timeout=240)
        if out.exists():
            (out/'scheduler_launch_receipt.json').write_text(json.dumps(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr),indent=2))
        if result.returncode:
            return dict(case=name,infrastructure_error=True,returncode=result.returncode)
        while time.monotonic()-began<7200:
            if (out/'result.json').exists():
                r=read(out/'result.json');return dict(case=name,outcome=r['outcome'],wall_s=time.monotonic()-began)
            if (out/'failure.json').exists():
                return dict(case=name,infrastructure_error=read(out/'failure.json'))
            time.sleep(2.)
        return dict(case=name,infrastructure_error='wall_watchdog_no_auto_retry')
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(worker,item) for item in zip(CASES,[0,1,3,4])]
        for future in concurrent.futures.as_completed(futures):
            result=future.result();results.append(result);print(json.dumps(result),flush=True)
            (ROUND/'scheduler_events.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    (ROUND/'STOP_SEMANTICS').touch()
    service.wait(timeout=30);service_log.close()
    (ROUND/'scheduler_completion.json').write_text(json.dumps({'cases':results,'expected':4,'completed':sum((ROUND/name/'result.json').exists() for name in CASES)},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if not PRE.exists():
        prepare()
    if not args.prepare_only:
        run()
