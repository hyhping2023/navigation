"""One additional original-06 regression for incremental stage-2 recovery."""
from pathlib import Path
import hashlib,json,os,shlex,shutil,subprocess,time

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_stage2_20261030_preflight_v2'
ROUND=ROOT/'depth_method/outputs/femto_stage2_native_20261030_v2'
NAME='workarea_random_cold_start_06'


def main():
    PRE.mkdir(parents=True,exist_ok=False);ROUND.mkdir(exist_ok=False)
    manifest=json.loads((ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1/setup_manifest.json').read_text())
    case=next(c for c in manifest['cases']if c['id']==NAME)
    (PRE/'setup_manifest.json').write_text(json.dumps(dict(manifest,cases=[case]),indent=2)+'\n')
    baseline=json.loads((ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())
    paths=[]
    for directory,pattern in [('femto_dev','*.py'),('evaluation','*.py'),('rgbdnav','*.py'),('config','*.json'),('assets','femto_nominal_self_depth.*')]:
        paths+=list((ROOT/'depth_method'/directory).glob(pattern))
    paths += [ROOT/'our_method'/name for name in baseline['frozen_runtime_source_sha256']]
    paths += [ROOT/'depth_method/scripts'/name for name in ['run_stage2_incremental.py','launch_femto_stage2_incremental.py',
        'run_femto_stage2_incremental_native.py','serve_femto_three_stage_semantics.py','replay_stage2_leases.py']]
    hashes={}
    for path in sorted(set(paths)):
        rel=path.relative_to(ROOT);dest=PRE/'frozen_source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        hashes[str(rel)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for source,dest in [(ROOT/'our_method/third_party/sam3',PRE/'frozen_source/our_method/third_party/sam3'),(ROOT/'our_method/rgbnav/weights',PRE/'frozen_source/our_method/rgbnav/weights')]:
        dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(source,target_is_directory=True)
    (PRE/'frozen_source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    shutil.copy2(ROOT/'depth_method/outputs/stage2_tests_20261030_v2.xml',PRE/'engineering_tests.xml')
    experiment=dict(revision='rgbd-stage2-v2',scope='one_additional_original_06_development_attempt',case=case,
        original_start_unchanged=True,prior_radius_m=.5,prior_rolls=False,new_sensor_information=False,
        max_observation_views=12,minimum_view_angle_rad=.06,zero_command_timeout_s=8.,
        exact_filter_image_cache_only=True,unknown_free=False,reverse_allowed=False,
        parent_round='depth_method/outputs/femto_stage2_native_20261030_v1',
        preflight=str(PRE.relative_to(ROOT)),output=str(ROUND.relative_to(ROOT)),frozen_files=len(hashes),
        frozen_before_execution=True,native_limit_s=90,auto_policy_retries=0)
    for p in [PRE/'experiment.json',ROOT/'depth_method/stage2_incremental_experiment.json']:
        p.write_text(json.dumps(experiment,ensure_ascii=False,indent=2)+'\n')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (ROUND/'semantic_worker.log').open('w')as log:
        service=subprocess.Popen([str(ROOT/'our_method/.venv/bin/python'),str(PRE/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),'--round',str(ROUND),'--gpu','6'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (ROUND/'semantic_service_launch.json').write_text(json.dumps({'pid':service.pid,'gpu':6}))
        began=time.monotonic()
        while not (ROUND/'semantic_worker_0_ready.json').exists():
            if service.poll()is not None or time.monotonic()-began>240:raise RuntimeError('v2 semantic service failed; log retained')
            time.sleep(1.)
        command=['env','FEMTO_WORKSPACE='+str(ROOT),'/tmp/kitchen-nav-tools/bin/python',str(PRE/'frozen_source/depth_method/scripts/launch_femto_stage2_incremental.py'),
                 '--output',str(ROUND/NAME),'--cases',str(PRE/'setup_manifest.json'),'--case-id',NAME,'--gpu','5','--duration','90','--detector']
        result=subprocess.run(['ssh','-o','BatchMode=yes','fyp',shlex.join(command)],capture_output=True,text=True,timeout=240)
        (ROUND/'scheduler_launch_receipt.json').write_text(json.dumps({'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr},indent=2))
        if result.returncode:raise RuntimeError('v2 launch failed')
        began=time.monotonic()
        while not (ROUND/NAME/'result.json').exists():
            if (ROUND/NAME/'failure.json').exists():raise RuntimeError('v2 native failure; log retained')
            if time.monotonic()-began>7200:raise TimeoutError('v2 wall watchdog')
            time.sleep(2.)
        (ROUND/'STOP_SEMANTICS').touch();service.wait(timeout=30)
    print((ROUND/NAME/'result.json').read_text(),flush=True)


if __name__=='__main__':main()
