"""Predeclare and execute frozen repetitions, then original36, behind strict gates.

Every listed case runs once. Repetitions are declared before their outcomes,
never triggered as a retry of a failure. A failed gate ends this execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import concurrent.futures
import threading
import shutil
import shlex

ROOT=Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(folder,expected):
    required=['completion_receipt.json','validation_final.json','report/browser_validation.json']
    if not all((folder/name).exists() for name in required):return None
    result,validation,browser=[read(folder/name) for name in required]
    return bool(result['executed']==expected and len(result['cases'])==expected and
        result['strict']==expected and result['collisions']==0 and
        result['all_safety_replays_passed'] and result.get('actual_sources_match_frozen',False) and
        result['protected_assets']['passed'] and validation['passed'] and browser['passed'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed-round',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    seed=a.seed_round.resolve();out=a.output.resolve();out.mkdir(exist_ok=False,parents=True)
    snapshot=read(seed/'frozen_source_sha256.json');experiment=read(seed/'experiment.json')
    timing_registration=read(ROOT/'depth_method/full36_experiment.json')
    expected_cases=['workarea_random_cold_start_06','door_cold_start_05']
    if experiment['cases']!=expected_cases:raise ValueError('Original two-case gate required')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    lock=threading.Lock();prepare_lock=threading.Lock()
    def record(value):
        with lock:
            temporary=out/'status.tmp.json'
            temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(out/'status.json')
            print(json.dumps(value,ensure_ascii=False),flush=True)
    allocations=[dict(slots=['0:20','4:0'],semantic_gpu=1),dict(slots=['5:20','6:0'],semantic_gpu=4),
                 dict(slots=['1:20','7:20'],semantic_gpu=0)]
    full_slots=[f'{gpu}:{offset}' for gpu in [1,4,5,6,7] for offset in [0,20]]
    plan=dict(seed=str(seed),implementation_revision=experiment['implementation_revision'],
        source_sha256=sha(seed/'frozen_source_sha256.json'),
        repetitions=[dict(directory='repetition_'+str(i),cases=expected_cases) for i in range(1,4)],
        full36_directory='original36',native_seconds_limit=experiment['native_seconds_limit'],
        original_manifest_sha256=experiment['original_manifest_sha256'],
        gates='original2 strict2/2, all6 frozen repetitions strict6/6, zero collisions and all causal braking/source/video checks',
        no_automatic_policy_retries=True,gate_failure_stops_future_runs=True,
        repetitions_are_not_independent_holdout=True,foreign_GPU2_excluded=True,foreign_GPU3_excluded=True,foreign_GPUs_excluded=[2,3],
        repetition_parallel_allocations=allocations,all_three_pairs_declared_before_results=True,
        full36_slots=full_slots,full36_semantic_gpu=0,full36_audit_workers=6,
        full36_cold_sim_limit_s=timing_registration['cold_sim_limit_s'],
        full36_continuous_sim_limit_s=timing_registration['continuous_sim_limit_s'],
        full36_timing_registration_sha256=sha(ROOT/'depth_method/full36_experiment.json'),
        rendering_parallel_workers=4,wall_times_not_compared_across_different_concurrency=True,
        native_slot_wait_limit_s=7200,existing_native_runs_never_killed=True,
        orchestrator_sha256=sha(Path(__file__)))
    (out/'predeclared_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    shutil.copy2(__file__,out/'orchestrator_source.py')
    def wait(folder,expected):
        began=time.monotonic()
        while time.monotonic()-began<21600:
            accepted=gate(folder,expected)
            if accepted is not None:return accepted
            receipt=folder/'repair_processing_receipt.json'
            if receipt.exists() and not read(receipt)['passed']:return False
            time.sleep(5.)
        record(dict(status='gate_wait_timeout',round=str(folder),new_policy_retry=False))
        return False
    def unchanged():
        return all((ROOT/name).exists() and sha(ROOT/name)==digest for name,digest in snapshot.items())
    def run(command,name):
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(name+' failed; original logs retained')
    def wait_for_slots(slots):
        ports=[19680+int(value.split(':')[0])+int(value.split(':')[1]) for value in slots]
        code="import socket,errno,json\nports="+repr(ports)+"\nbusy=[]\nfor port in ports:\n s=socket.socket();s.settimeout(.1)\n try: result=s.connect_ex(('127.0.0.1',port))\n except OSError: result=-1\n s.close()\n if result!=errno.ECONNREFUSED: busy.append(port)\nprint(json.dumps(busy))"
        command=['ssh','-o','BatchMode=yes','fyp',shlex.join(['/tmp/kitchen-nav-tools/bin/python','-c',code])]
        began=time.monotonic()
        while time.monotonic()-began<7200:
            probe=subprocess.run(command,capture_output=True,text=True,timeout=30)
            if probe.returncode:raise RuntimeError('Read-only native slot query failed')
            busy=json.loads(probe.stdout)
            if not busy:return
            record(dict(status='waiting_for_existing_native_slots',busy_ports=busy,slots=slots,existing_runs_interrupted=False))
            time.sleep(5.)
        raise TimeoutError('Existing native slots still occupied; no run interrupted')
    def execute(folder,all_cases=False,allocation=None):
        if not unchanged():raise RuntimeError('Working runtime differs from selected freeze; refusing mixed-source runs')
        command=[sys.executable,str(ROOT/'depth_method/scripts/run_nav3d_development.py'),
            '--mode','prepare','--output',str(folder),'--duration',str(
                max(timing_registration['cold_sim_limit_s'],timing_registration['continuous_sim_limit_s'])
                if all_cases else experiment['native_seconds_limit'])]
        if all_cases:command.append('--all-cases')
        with prepare_lock:run(command,folder.name+'_prepare')
        if read(folder/'frozen_source_sha256.json')!=snapshot:raise RuntimeError('Prepared runtime differs from seed')
        command=[sys.executable,str(ROOT/'depth_method/scripts/run_nav3d_gpu_slots.py'),
            '--round',str(folder),'--semantic-gpu',str(0 if all_cases else allocation['semantic_gpu'])]
        if all_cases:command.append('--original36-time-limits')
        slots=full_slots if all_cases else allocation['slots']
        for slot in slots:
            command+=['--slot',slot]
        wait_for_slots(slots)
        record(dict(status='running_original36' if all_cases else 'running_predeclared_repetition',round=str(folder)))
        audit_command=[sys.executable,str(ROOT/'depth_method/scripts/audit_nav3d_round_parallel.py'),
                       '--round',str(folder),'--workers','6' if all_cases else '2']
        audit_log=(out/(folder.name+'_audit.log')).open('w')
        auditor=subprocess.Popen(audit_command,env=env,cwd=ROOT,stdout=audit_log,stderr=subprocess.STDOUT)
        run(command,folder.name+'_native')
        code=auditor.wait();audit_log.close()
        if code:raise RuntimeError('Frozen causal audit failed; logs retained')
        def render(name):
            case=folder/'native'/name;media=folder/'report/cases'/name
            if (case/'result.json').exists() and not (media/'media.json').exists():
                run([sys.executable,str(ROOT/'depth_method/scripts/render_nav3d_case.py'),
                     '--case',str(case),'--output',str(media)],folder.name+'_'+name+'_render')
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as renderers:
            list(renderers.map(render,read(folder/'experiment.json')['cases']))
        run([sys.executable,str(ROOT/'depth_method/scripts/finish_nav3d_repair_reports.py'),'--round',str(folder)],folder.name+'_report')
        return wait(folder,36 if all_cases else 2)
    record(dict(status='waiting_original_two_case_gate',round=str(seed),new_native_executions=0))
    if not wait(seed,2):
        record(dict(status='original_two_case_gate_not_met',repetitions_executed=0,full36_executed=False,navigation_accepted=False));return
    def repetition(index):
        try:return execute(out/('repetition_'+str(index)),allocation=allocations[index-1])
        except Exception as error:
            record(dict(status='repetition_infrastructure_error',repetition=index,error=repr(error),policy_retry=False));return False
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as repetitions:
        accepted=list(repetitions.map(repetition,range(1,4)))
    if not all(accepted):
        record(dict(status='frozen_repetition_gate_not_met',repetition_gates=accepted,full36_executed=False,navigation_accepted=False));return
    accepted=execute(out/'original36',True)
    record(dict(status='original36_complete',all36_strict=accepted,full36_executed=True,
                real_hardware_or_realtime_accepted=False))


if __name__=='__main__':main()
