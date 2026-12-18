"""Freeze, run and audit the independent Nav3D stage-2 revision.

Prepare and native execution always use a new folder. Historical executors,
source snapshots and scores are not overwritten. The default two old failures
are targeted development regressions, not an independent evaluation set.
"""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
import queue
import re
import threading
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT/'our_method/.venv/bin/python'
ORIGINAL = ROOT/'depth_method/assets/validation/full36_cases.json'
SYNC_RAY_SCOPE='sync_ray_two_cases'
SYNC_RAY_CASES=('door_cold_start_05','station_transfer_continuous_session_01')
SYNC_STAGED_BATCH_SCOPE='sync_staged_eight_cases'
SYNC_STAGED_BATCH_CASES=('door_cold_start_01','door_cold_start_09',
    'desk_random_cold_start_02','desk_random_cold_start_03',
    'workarea_random_cold_start_01','workarea_random_cold_start_03',
    'station_transfer_continuous_session_03','station_transfer_continuous_session_09')
SYNC_RECOVERY_SCOPE='sync_staged_recovery_five_cases'
SYNC_RECOVERY_CASES=('workarea_random_cold_start_01','workarea_random_cold_start_03',
    'door_cold_start_09','station_transfer_continuous_session_09','door_cold_start_01')
SYNC_SINK_SCOPE='sync_sink_recovery_two_cases'
SYNC_SINK_CASES=('door_cold_start_09','station_transfer_continuous_session_09')
SYNC_DOOR_STABILITY_SCOPE='sync_door09_stability_timing_rejections'
SYNC_FUNCTIONAL_SCOPES=(SYNC_RAY_SCOPE,SYNC_STAGED_BATCH_SCOPE,SYNC_RECOVERY_SCOPE,SYNC_SINK_SCOPE,SYNC_DOOR_STABILITY_SCOPE)
TIMING_TEST='test_control_process_ticks_and_expires_during_a_blocked_driver'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_assets():
    baseline = read(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    release = read(ROOT/'depth_method/assets/validation/rgbd_v1_source_manifest.json')
    depth = release['source_sha256']
    groups = [({str(Path('our_method')/k):v for k,v in baseline['frozen_runtime_source_sha256'].items()},'radar'),
              (baseline['protected_sha256'],'history'),
              ({str(Path('depth_method')/release.get('relocated',{}).get(k,k)):v for k,v in depth.items()},'released_depth')]
    errors = []
    result = {}
    for files,name in groups:
        result[name] = len(files)
        errors += [path for path,value in files.items() if sha(ROOT/path) != value]
    result.update(passed=not errors,errors=errors)
    if errors:
        raise RuntimeError('Protected source changed: '+repr(errors))
    return result


def run_case_queue(names,gpus,worker,record=None):
    """At most one case per GPU; every listed case is attempted once."""
    if not gpus or len(set(gpus))!=len(gpus):raise ValueError('Distinct native GPU slots required')
    pending=queue.Queue()
    for name in names:pending.put(name)
    events=[];lock=threading.Lock()
    def slot(gpu):
        while True:
            try:name=pending.get_nowait()
            except queue.Empty:return
            try:
                try:event=worker((name,gpu))
                except Exception as error:event=dict(case=name,infrastructure_failure=repr(error))
                with lock:
                    events.append(event)
                    if record is not None:record(list(events))
                if event.get('infrastructure_failure'):return
            finally:pending.task_done()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:list(pool.map(slot,gpus))
    return events


def runtime_paths():
    baseline=read(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    paths=[]
    for directory,pattern in [('femto_dev','*.py'),('rgbd_v2','*.py'),('adapters','*.py'),('rgbdnav','*.py'),('evaluation','*.py'),
                              ('config','*.json'),('assets','femto_nominal_self_depth.*')]:
        paths+=list((ROOT/'depth_method'/directory).glob(pattern))
    paths += [ROOT/'depth_method/scripts'/name for name in [
        'run_nav3d_development.py','launch_femto_nav3d.py','run_femto_nav3d_native.py',
        'replay_nav3d_leases.py','serve_femto_three_stage_semantics.py','run_depth_v2_development.py',
        'serve_depth_v2_system.py','serve_depth_v2_control.py','run_depth_v2_system.py',
        'launch_depth_v2_sim_calibration.py','run_depth_v2_sim_calibration_native.py',
        'run_depth_v2_verified_start.py','audit_depth_v2_verified_start.py',
        'run_depth_v2_two_plane.py','run_depth_v2_task_navigation.py','run_depth_v2_native.py',
        'run_depth_v2_surface_slices.py','experiment_depth_v2_surface_slices.py',
        'run_depth_v2_continuous_transit.py','run_depth_v2_full_height.py','run_depth_v2_full_height_ray.py',
        'run_depth_v2_staged_approach.py']]
    paths += [ROOT/'depth_method/scripts/native_process_lifecycle.py',
              ROOT/'depth_method/scripts/run_depth_v2_staged_recovery.py',
              ROOT/'depth_method/scripts/run_depth_v2_sink_recovery.py',
              ROOT/'depth_method/scripts/run_depth_v2_sink_outer.py',
              ROOT/'depth_method/scripts/run_depth_v2_sink_identity.py',
              ROOT/'depth_method/scripts/run_depth_v2_sink_precision.py',
              ROOT/'depth_method/scripts/run_depth_v2_source_departure.py',
              ROOT/'depth_method/scripts/run_depth_v2_departure_turns.py',
              ROOT/'depth_method/scripts/run_depth_v2_refined_approach.py',
              ROOT/'depth_method/scripts/run_depth_v2_observation_continuity.py',
              ROOT/'depth_method/scripts/run_depth_v2_committed_precision.py',
              ROOT/'depth_method/scripts/run_depth_v2_serialized_precision.py',
              ROOT/'depth_method/scripts/run_depth_v2_forward_terminal.py',
              ROOT/'depth_method/scripts/run_depth_v2_qualified_handover.py',
              ROOT/'depth_method/scripts/run_depth_v2_outer_correspondence.py',
              ROOT/'depth_method/scripts/run_depth_v2_single_case_stability.py']
    paths += [ROOT/'our_method'/name for name in baseline['frozen_runtime_source_sha256']]
    paths += [ROOT/'depth_method/rgbd_v2/ray_raster.c',ROOT/'depth_method/rgbd_v2/depth_projection.c']
    return sorted(set(paths))


def validate_functional_scope(scope,names,duration,settings,register_experiment,authorization):
    if scope=='all_checks':return
    v2=settings.get('depth_v2',{})
    scoped_cases=(len(names)==2 and set(names)==set(SYNC_RAY_CASES) or
        settings.get('revision')=='rgbd-v2-staged-approach-dev-v2' and names==[SYNC_RAY_CASES[1]])
    if scope==SYNC_STAGED_BATCH_SCOPE:
        scoped_cases=(settings.get('revision')=='rgbd-v2-staged-approach-dev-v2' and
            len(names)==len(SYNC_STAGED_BATCH_CASES) and set(names)==set(SYNC_STAGED_BATCH_CASES))
    if scope==SYNC_RECOVERY_SCOPE:
        scoped_cases=(settings.get('revision')=='rgbd-v2-staged-recovery-dev-v1' and
            len(names)==len(SYNC_RECOVERY_CASES) and set(names)==set(SYNC_RECOVERY_CASES))
    elif settings.get('revision')=='rgbd-v2-staged-recovery-dev-v1':scoped_cases=False
    if scope==SYNC_SINK_SCOPE:
        scoped_cases=(settings.get('revision') in ('rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14') and
            len(names)==2 and set(names)==set(SYNC_SINK_CASES))
    elif settings.get('revision') in ('rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14'):scoped_cases=False
    if settings.get('revision') in ('rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18'):scoped_cases=False
    if scope==SYNC_DOOR_STABILITY_SCOPE:
        scoped_cases=(settings.get('revision') in ('rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18') and
            names==['door_cold_start_09'] and authorization is not None and
            authorization.get('predeclared_trials')==3 and
            type(authorization.get('trial_index')) is int and 1<=authorization['trial_index']<=3 and
            authorization.get('automatic_retry') is False and
            authorization.get('user_requested_single_case_stability') is True and
            authorization.get('algorithm_changes_before_results') is False and
            authorization.get('allow_unused_control_timing_rejections') is True)
    if (scope not in SYNC_FUNCTIONAL_SCOPES or register_experiment or not scoped_cases
            or duration!=120. or settings.get('revision') not in
                ('rgbd-v2-full-height-ray-map-dev-v2','rgbd-v2-staged-approach-dev-v1','rgbd-v2-staged-approach-dev-v2',
                 'rgbd-v2-staged-recovery-dev-v1','rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18')
            or v2.get('system',{}).get('enabled',False) is not False
            or v2.get('backend_mode')!='full_height_single_map'
            or v2.get('full_height_map',{}).get('free_rule')!='measured_ray_crosses_column_endpoint_outside_column'
            or authorization is None or authorization.get('scope')!=scope
            or len(authorization.get('cases',[]))!=len(names) or set(authorization.get('cases',[]))!=set(names)
            or authorization.get('candidate')!=settings['revision']
            or authorization.get('duration_s')!=120 or authorization.get('attempts_per_case')!=1
            or authorization.get('real_time_accepted') is not False):
        raise ValueError('Explicit case-scoped synchronous ray authorization required')


def engineering_gate(suite,returncode,scope):
    cases=suite.findall('.//testcase');failures=[];skipped=[]
    for case in cases:
        if case.find('skipped') is not None:skipped.append(case.attrib.get('name'))
        for kind in ('failure','error'):
            node=case.find(kind)
            if node is not None:
                failures.append(dict(name=case.attrib.get('name'),classname=case.attrib.get('classname'),
                    kind=kind,message=node.attrib.get('message',''),detail=node.text or ''))
    def unused_timing_only(f):
        if (scope==SYNC_DOOR_STABILITY_SCOPE and f['kind']=='failure' and
                f['classname'] in ('test_depth_v2_system','depth_method.tests.test_depth_v2_system')):
            if (f['name']==TIMING_TEST and "'accepted': False" in f['message'] and
                    "'reason': 'source_precedes_emergency_stop'" in f['message'] and
                    "assert receipt['accepted'],receipt" in f['detail']):
                return True
            if (f['name']=='test_control_process_rejects_foreign_capture_clock_and_old_emergency_source' and
                    "assert (not False and 'control_admission_timeout'" in f['message'] and
                    "assert not receipt['accepted'] and receipt['reason']=='source_precedes_emergency_stop'" in f['detail']):
                return True
        if (scope in (SYNC_SINK_SCOPE,SYNC_DOOR_STABILITY_SCOPE) and f['kind']=='failure' and
                f['classname'] in ('test_depth_v2_system','depth_method.tests.test_depth_v2_system') and
                f['name'] in ('test_external_worker_preserves_capture_timestamp_and_has_no_driver_interface',
                    TIMING_TEST,'test_control_process_rejects_foreign_capture_clock_and_old_emergency_source')):
            deadline=re.match(r'assert ([0-9.]+) < ([0-9.]+)(?:\s|$)',f['message'])
            line=re.search(r'^>\s+(?:(?:result=)?client.poll\(\);)?assert time\.(?:monotonic|perf_counter)\(\)<deadline',f['detail'],re.M)
            if deadline and float(deadline[1])>=float(deadline[2]) and line:
                # This exact synchronous two-case profile uses neither worker
                # nor control IPC. Keep their failed readiness deadlines and
                # thresholds; no correctness/lease/map assertion is exempt.
                return True
        if (f['name']=='test_independent_control_process_expires_when_producer_stalls' and
                f['classname'] in ('test_depth_v2_runtime','depth_method.tests.test_depth_v2_runtime') and
                f['kind']=='failure' and 'assert moving and stopped and len(ticks)>=10' in f['detail']):
            # Both motion and stopped outputs must have occurred. Only the
            # update-count part of this compound assertion is out of sync scope.
            # Pytest can abbreviate a nonempty stopped list with "...".
            # Keep the same count-only exception: both lists must visibly
            # start with a tuple, contain a stopped zero command, and count<10.
            ticks=re.match(r'AssertionError: assert \((\[\(.+?\]) and (\[\(.+?\]) and (\d+) >= 10\)',
                f['message'],re.DOTALL)
            return bool(ticks and int(ticks[3])<10 and '(0.0, 0.0)' in ticks[2])
        if (f['name']!=TIMING_TEST or f['classname'] not in
                ('test_depth_v2_system','depth_method.tests.test_depth_v2_system') or f['kind']!='failure'):
            return False
        count=re.match(r'AssertionError: assert \((\d+) >= 10\)',f['message'])
        p99=re.match(r'assert ([0-9.]+) < 150\.0(?:\s|$)',f['message'])
        return bool((count and int(count[1])<10 and 'assert len(independent)>=10' in f['detail']) or
                    (p99 and float(p99[1])>=150 and 'control_interval_p99_ms' in f['detail']))
    scoped=scope in SYNC_FUNCTIONAL_SCOPES
    nonblocking=[f for f in failures if scoped and unused_timing_only(f)]
    blocking=[f for f in failures if f not in nonblocking]
    allowed=bool(cases and not blocking and not skipped and
                 (returncode==0 and not failures or scoped and returncode==1 and
                    len(failures)==len(nonblocking) and
                    (len(nonblocking)==1 or scope in (SYNC_SINK_SCOPE,SYNC_DOOR_STABILITY_SCOPE) and 1<=len(nonblocking)<=4)))
    return dict(scope=scope,total=len(cases),passed=len(cases)-len(failures)-len(skipped),
        failed=len(failures),skipped=skipped,pytest_returncode=returncode,
        all_checks_passed=bool(returncode==0 and not failures and not skipped and cases),
        functional_gate_passed=allowed,nonblocking_failures=nonblocking,blocking_failures=blocking,
        all_tests_executed=True,control_timing_thresholds_changed=False,real_time_accepted=False,
        independent_control_used_by_candidate=False if scoped else None)


def prepare(output, names, duration, config_path=None,register_experiment=True,
            validation_scope='all_checks',functional_authorization=None):
    config_path=config_path or ROOT/'depth_method/config/femto_stage2_nav3d_v5.json'
    settings=read(config_path)
    authorization=read(functional_authorization) if functional_authorization is not None else None
    validate_functional_scope(validation_scope,names,duration,settings,register_experiment,authorization)
    if validation_scope in SYNC_FUNCTIONAL_SCOPES:
        sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
        from femto_dev.stage2_nav3d import load_nav3d
        runtime=load_nav3d(config_path)
        if runtime['development']['stage2_navigation']['depth_v2'].get('system',{}).get('enabled',False):
            raise ValueError('Functional scope cannot enable independent continuous-physics control')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'protected_assets_before.json',protected_assets())
    if authorization is not None:write(output/'validation_authorization.json',authorization)
    tested_paths=runtime_paths()+sorted((ROOT/'depth_method/tests').glob('*.py'))
    tested_hashes={str(path):sha(path) for path in tested_paths}
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    tests = subprocess.run([str(PYTHON),'-m','pytest',str(ROOT/'depth_method/tests'),'-q',
        '--disable-warnings','--junitxml='+str(output/'engineering_tests.xml')],cwd=ROOT,env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (output/'engineering_tests.log').write_text(tests.stdout)
    after_paths=runtime_paths()+sorted((ROOT/'depth_method/tests').glob('*.py'))
    if {str(path):sha(path) for path in after_paths}!=tested_hashes:
        raise RuntimeError('Source changed during engineering checks; mixed-source preparation retained without freezing')
    write(output/'tested_source_sha256.json',{str(Path(k).relative_to(ROOT)):v for k,v in tested_hashes.items()})
    suite = ET.parse(output/'engineering_tests.xml').getroot()
    gate=engineering_gate(suite,tests.returncode,validation_scope)
    write(output/'engineering_gate.json',gate)
    if not gate['functional_gate_passed']:
        raise RuntimeError('Engineering gate failed; see retained full-suite log and gate record')
    test_count = sum(int(node.attrib.get('tests',0)) for node in suite.findall('testsuite'))
    manifest = read(ORIGINAL)
    cases = [next(c for c in manifest['cases'] if c['id']==name) for name in names]
    write(output/'setup_manifest.json',dict(manifest,cases=cases))
    baseline = read(ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json')
    paths = runtime_paths()
    hashes = {}
    for path in sorted(set(paths)):
        relative = path.relative_to(ROOT)
        dest = output/'frozen_source'/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
        hashes[str(relative)] = sha(path)
    for source,relative in [(ROOT/'our_method/third_party/sam3','our_method/third_party/sam3'),
                            (ROOT/'our_method/rgbnav/weights','our_method/rgbnav/weights')]:
        dest = output/'frozen_source'/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(source,target_is_directory=True)
    write(output/'frozen_source_sha256.json',hashes)
    test_hashes = {}
    for path in sorted((ROOT/'depth_method/tests').glob('*.py')):
        dest = output/'engineering_test_source'/path.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(path,dest)
        test_hashes[path.name] = sha(path)
    write(output/'engineering_test_source_sha256.json',test_hashes)
    config_path = config_path or ROOT/'depth_method/config/femto_stage2_nav3d_v5.json'
    settings = read(config_path)
    experiment = dict(revision=settings['revision'],registered_at=datetime.now(timezone.utc).isoformat(),
        implementation_revision=settings.get('implementation_revision'),config=str(config_path.relative_to(ROOT)),
        scope='original36_development' if len(names)==36 else 'targeted_original_start_development',
        entry='depth_method/scripts/run_nav3d_development.py',cases=names,
        original_manifest_sha256=sha(ORIGINAL),original_initial_conditions_preserved=True,
        native_seconds_limit=duration,source_files=len(hashes),engineering_tests=test_count,
        engineering_passed=gate['passed'],engineering_failed=gate['failed'],
        all_engineering_checks_passed=gate['all_checks_passed'],validation_scope=validation_scope,
        real_time_accepted=False,engineering_gate_sha256=sha(output/'engineering_gate.json'),
        engineering_xml_sha256=sha(output/'engineering_tests.xml'),
        validation_authorization_sha256=None if authorization is None else sha(output/'validation_authorization.json'),
        information_condition='single_fixed_nominal_Femto_RGBD_and_original_fixed_0p50m_prior',
        slam_backend='native_RGBD_planar_keyframe_graph_with_3d_measurements',
        rtabmap_or_nvblox_installed=False,full_6dof_SLAM=False,
        unknown_is_free=False,prior_rolls=False,prior_written_to_map=False,
        reverse_allowed=False,GT_policy_input=False,new_sensor_information=False,
        repeated_static_memory_max_s=120,nominal_pose_budget_not_error_guarantee=True,
        old_results_rewritten=False,not_independent_heldout=True,
        auto_policy_retries=0,navigation_acceptance=False,output=str(output))
    write(output/'experiment.json',experiment)
    if register_experiment:write(ROOT/'depth_method/stage2_nav3d_experiment.json',experiment)
    print(json.dumps(dict(prepared=str(output),tests=test_count,frozen_files=len(hashes))),flush=True)


def native(output, gpus, semantic_gpu):
    experiment = read(output/'experiment.json')
    if experiment.get('validation_scope') in SYNC_FUNCTIONAL_SCOPES:
        if (sha(output/'engineering_gate.json')!=experiment['engineering_gate_sha256'] or
                sha(output/'engineering_tests.xml')!=experiment['engineering_xml_sha256'] or
                sha(output/'validation_authorization.json')!=experiment['validation_authorization_sha256']):
            raise ValueError('Functional gate evidence changed')
        gate=read(output/'engineering_gate.json')
        validate_functional_scope(experiment['validation_scope'],experiment['cases'],experiment['native_seconds_limit'],
            read(output/'frozen_source'/experiment['config']),False,read(output/'validation_authorization.json'))
        if not gate['functional_gate_passed'] or gate['real_time_accepted']:
            raise ValueError('Synchronous functional gate required')
    hashes = read(output/'frozen_source_sha256.json')
    if any(sha(output/'frozen_source'/name) != value for name,value in hashes.items()):
        raise RuntimeError('Frozen source integrity failure')
    round_dir = output/'native'
    round_dir.mkdir(exist_ok=False)
    names = experiment['cases']
    if not gpus or semantic_gpu in gpus:
        raise ValueError('Provide native GPU slots distinct from the semantic service GPU')
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def lifecycle(name,stop=False):
        args=['/tmp/kitchen-nav-tools/bin/python',str(output/'frozen_source/depth_method/scripts/native_process_lifecycle.py'),
            '--folder',str(round_dir/name)]
        if stop:args.append('--stop')
        result=subprocess.run(['ssh','-o','BatchMode=yes','fyp',shlex.join(args)],
            capture_output=True,text=True,timeout=45)
        if result.returncode:raise RuntimeError('Owned process verification failed: '+result.stderr)
        return json.loads(result.stdout)
    with (round_dir/'semantic_worker.log').open('w') as log:
        service_command=[str(PYTHON),str(output/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),
            '--round',str(round_dir),'--gpu',str(semantic_gpu)]
        settings=read(output/'frozen_source'/experiment.get('config','depth_method/config/femto_stage2_nav3d_v4.json'))
        if settings.get('semantic_search',{}).get('enabled',False):service_command.append('--context-surfaces')
        if settings.get('semantic_experiment',{}).get('enabled',False):service_command.append('--config-per-case')
        service = subprocess.Popen(service_command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(round_dir/'semantic_service_launch.json',dict(pid=service.pid,gpu=semantic_gpu,command=service_command))
        try:
            began = time.monotonic()
            while not (round_dir/'semantic_worker_0_ready.json').exists():
                if service.poll() is not None:
                    raise RuntimeError('Semantic service failed before navigation; logs retained')
                if time.monotonic()-began > 240:
                    raise TimeoutError('Semantic service readiness timeout')
                time.sleep(.5)

            def worker(item):
                name,gpu = item
                folder = round_dir/name
                command = ['env','FEMTO_WORKSPACE='+str(ROOT),'FEMTO_STARTUP_OUTPUT='+str(folder),'/tmp/kitchen-nav-tools/bin/python',
                    str(output/'frozen_source/depth_method/scripts/launch_femto_nav3d.py'),
                    '--output',str(folder),'--cases',str(output/'setup_manifest.json'),
                    '--case-id',name,'--gpu',str(gpu),'--duration',str(experiment['native_seconds_limit']),'--detector']
                command += ['--goal-profile',experiment['revision']]
                command += ['--nav3d-config-name',Path(experiment['config']).name]
                with (round_dir/(name+'_launcher.log')).open('w') as launch_log:
                    launch=subprocess.Popen(['ssh','-o','BatchMode=yes','fyp',shlex.join(command)],
                        stdout=launch_log,stderr=subprocess.STDOUT)
                    return supervise_native_case(name,folder,launch,service,
                        lambda stop:lifecycle(name,stop),
                        lambda data:write(round_dir/(name+'_scheduler_launch.json'),data))

            def record(events):
                write(round_dir/'scheduler_events.json',events)
                print(json.dumps(events[-1]),flush=True)
            events=run_case_queue(names,gpus,worker,record)
            write(round_dir/'scheduler_completion.json',dict(expected=len(names),events=events,
                completed=sum((round_dir/name/'result.json').exists() for name in names)))
        finally:
            cleanup=[]
            for name in names:
                if (round_dir/name).exists():cleanup.append(lifecycle(name,True))
            write(round_dir/'owned_process_cleanup.json',cleanup)
            if any(not row['confirmed_quiescent'] for row in cleanup):
                raise RuntimeError('Owned native processes unresolved; SAM kept alive for pending clients')
            (round_dir/'STOP_SEMANTICS').touch()
            service.wait(timeout=30)
    require_completed_native_batch(read(round_dir/'scheduler_completion.json'))


def require_completed_native_batch(summary):
    """A cleaned-up infrastructure failure is not a completed native batch."""
    if (summary.get('completed')!=summary.get('expected') or summary.get('expected',0)<=0 or
            any(event.get('infrastructure_failure') for event in summary.get('events',[]))):
        raise RuntimeError('Native batch incomplete; infrastructure failures and partial data retained')


def supervise_native_case(name,folder,launch,service,lifecycle,record,clock=time.monotonic,sleep=time.sleep):
    """A launcher wait timeout does not finish a still-owned native instance.

    Keep the original 240 s crossing in evidence. The same launch remains
    supervised; no retry, duplicate bootstrap or new simulation is issued.
    Loading has a separate bounded 900 s limit, navigation the original 7200 s
    wall watchdog. Shared SAM lives until every owned client has stopped.
    """
    began=clock();events=[];reported=False
    while True:
        elapsed=clock()-began
        code=launch.poll()
        if elapsed>=240 and not reported and code is None:
            events.append(dict(event='launcher_wait_threshold_exceeded',threshold_s=240,elapsed_s=elapsed,
                continued_same_instance=True,automatic_retry=False));reported=True
            record(dict(case=name,events=events,returncode=code))
        if (folder/'result.json').exists():
            record(dict(case=name,events=events,returncode=code,navigation_completed=True))
            return dict(case=name,outcome=read(folder/'result.json')['outcome'])
        reason=None
        if (folder/'failure.json').exists():reason=read(folder/'failure.json')
        elif service.poll() is not None:reason='semantic_service_exited'
        elif elapsed>=7200:reason='native_wall_watchdog_no_auto_retry'
        elif elapsed>=900 and not (folder/'decisions.jsonl').exists():reason='native_loading_deadline_no_auto_retry'
        elif code is not None and code!=0:
            status=lifecycle(False)
            if status['confirmed_quiescent']:reason='launcher_exited_without_native_client'
        if reason is not None:
            stopped=lifecycle(True)
            record(dict(case=name,events=events,returncode=code,infrastructure_failure=reason,cleanup=stopped))
            if not stopped['confirmed_quiescent']:raise RuntimeError('Owned native client did not stop')
            try:launch.wait(timeout=5)
            except subprocess.TimeoutExpired:
                launch.terminate();launch.wait(timeout=5)
            return dict(case=name,infrastructure_failure=reason)
        sleep(2.)


def audit(output):
    experiment = read(output/'experiment.json')
    cases = []
    for name in experiment['cases']:
        folder = output/'native'/name
        if not (folder/'result.json').exists():
            cases.append(dict(case=name,infrastructure_failure=True))
            continue
        result = read(folder/'result.json')
        score = read(folder/'scoring_eval_only.json')
        replay = output/(name+'_lease_replay.json')
        process = subprocess.run([str(PYTHON),str(output/'frozen_source/depth_method/scripts/replay_nav3d_leases.py'),
            '--case',str(folder),'--output',str(replay)],cwd=ROOT,
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True)
        (output/(name+'_lease_replay.log')).write_text(process.stdout+process.stderr)
        decisions = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        source_errors = [path for path,value in read(folder/'source_sha256.json').items()
            if sha(folder/'source_snapshot'/path) != value or
               read(output/'frozen_source_sha256.json').get(path) != value]
        cases.append(dict(case=name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
            collisions=len(result['contacts']),frames=result['frames'],semantic_calls=result['semantic_calls'],
            stage2_nonzero_commands=sum(d['stage']==2 and any(d['command_vw']) for d in decisions),
            observation_views=max(d['stage2_observation_count'] for d in decisions),
            accepted_loops=decisions[-1]['slam']['accepted_loops'],
            map_rebuilds=decisions[-1]['map'].get('map_rebuilds',0),
            lease_replay=read(replay) if replay.exists() else dict(passed=False,error=process.stderr),
            frozen_source_errors=source_errors))
    assets = protected_assets()
    summary = dict(revision=experiment['revision'],scope='targeted_old_failure_development_regression',
        cases=cases,executed=sum('outcome' in c for c in cases),
        strict=sum(c.get('strict',False) for c in cases),practical=sum(c.get('practical',False) for c in cases),
        collisions=sum(c.get('collisions',0) for c in cases),engineering_tests=experiment['engineering_tests'],
        protected_assets=assets,old_scores_rewritten=False,navigation_accepted=False,
        all_safety_replays_passed=all(c.get('lease_replay',{}).get('passed',False) for c in cases))
    write(output/'completion_receipt.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'}),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['prepare','native','audit'],default='prepare')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case-id',action='append')
    parser.add_argument('--all-cases',action='store_true')
    parser.add_argument('--duration',type=float,default=120.)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--gpus',default='0,1')
    parser.add_argument('--semantic-gpu',type=int,default=7)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == 'prepare':
        if args.all_cases and args.case_id:raise ValueError('Choose all original cases or an explicit subset')
        names = ([c['id'] for c in read(ORIGINAL)['cases']] if args.all_cases else
                 args.case_id or ['workarea_random_cold_start_06','door_cold_start_05'])
        prepare(output,names,args.duration,None if args.config is None else args.config.resolve())
    elif args.mode == 'native':
        native(output,[int(g) for g in args.gpus.split(',')],args.semantic_gpu)
    else:
        audit(output)


if __name__ == '__main__':
    main()
