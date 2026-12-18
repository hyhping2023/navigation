"""Two preregistered frozen-source repetitions, only after primary delivery passes.

The entry performs the original source, input, budget and complete-gate checks.
The shared GPU admission is evaluated once for both cross-role allocations,
before either simulation or perception service starts. No retry or tuning.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

PRIMARY=Path(__file__).resolve().parents[1];ROOT=PRIMARY.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17'
PYTHON=ROOT/'our_method/.venv/bin/python'
ENV=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    began=time.monotonic()
    while not (PRIMARY/'delivery_receipt.json').exists():
        if time.monotonic()-began>10800:raise TimeoutError('Primary full audit/report not delivered')
        time.sleep(5)
    delivered=read(PRIMARY/'delivery_receipt.json')
    scores=read(PRIMARY/'v4_task_scores.json')
    audit=read(PRIMARY/'audits/audit_summary.json')
    validation=read(PRIMARY/'v4_execution_validation.json')
    summary=read(PRIMARY/'navigation_summary.json')
    assert delivered['passed'] and audit['passed'] and validation['passed']
    if not (scores['successes']==scores['completed']==1 and summary['collisions']==0):
        write(PRIMARY/'repetitions_execution.json',dict(status='not_started_primary_task_not_passed',runs=0))
        return
    frozen=read(C/'source_sha256.json')
    assert all(sha(C/'source'/n)==v for n,v in frozen.items())
    gate=read(PRIMARY/'engineering/engineering_gate.json')
    assert gate['source_sha256']==frozen and gate['synchronous_checks_passed'] and gate['all_tests_executed']
    prepared=[]
    for i,pair in enumerate([dict(native=1,semantic=4),dict(native=4,semantic=1)],1):
        out=PRIMARY.with_name(PRIMARY.name+f'_repeat_{i:02d}');out.mkdir(exist_ok=False)
        tools=out/'evaluation_tools'
        shutil.copytree(PRIMARY/'evaluation_tools',tools,ignore=shutil.ignore_patterns('__pycache__'))
        for n in ['protected_artifact_baseline.json','candidate_change_scope.json','physics_owner_offline_audit.json','archived_failure_replay.json','archived_pending_view_replay.json','archived_entry_heading_replay.json','archived_completed_view_support_probe.json','archived_completed_view_handover_replay.json','archived_goal_scan_probe.json']:
            shutil.copy2(PRIMARY/n,out/n)
        (out/'engineering').symlink_to(PRIMARY/'engineering',target_is_directory=True)
        plan=read(PRIMARY/'experiment_plan.json')
        plan.update(cases=['kitchen20_12'],gpu_pairs=[pair],engineering_reexecuted=False,
            engineering_reuse_source=str((PRIMARY/'engineering/engineering_gate.json').relative_to(ROOT)),
            engineering_reuse_sha256=sha(PRIMARY/'engineering/engineering_gate.json'),
            current_scene_selection_sha256=sha(ROOT/'classroom_scene/current_evaluation.json'),
            frozen_repetition=True,repetition_index=i,repeat_of=str(PRIMARY.relative_to(ROOT)),
            scope='same_initial_condition_frozen_source_repetition',
            conditional_repeats=dict(additional_runs=0,automatic_parameter_tuning=False))
        write(out/'experiment_plan.json',plan)
        subprocess.run([str(PYTHON),str(C/'batch.py'),'--mode','prepare','--output',str(out)],
            cwd=ROOT,env=ENV,check=True,stdout=(out/'prepare.log').open('w'),stderr=subprocess.STDOUT)
        for relative in ['our_method/third_party/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz',
                         'our_method/rgbnav/weights/sam3.1/sam3.1_multiplex.pt']:
            assert (out/'runs/kitchen20_12/frozen_source'/relative).resolve()==(ROOT/relative).resolve()
        snapshot=out/'candidate_source';snapshot.mkdir();hashes={}
        for p in C.iterdir():
            if p.is_file():shutil.copy2(p,snapshot/p.name);hashes[p.name]=sha(p)
        shutil.copytree(C/'tests',snapshot/'tests')
        write(out/'candidate_auxiliary_sha256.json',hashes)
        write(out/'model_assets_preflight.json',dict(passed=True,original_assets_verified=True,model_replaced=False))
        # Reporting only: preserve the reused check's origin and the repetition
        # identity in the registration and explanatory text.
        p=tools/'finalize.py';s=p.read_text()
        s=s.replace("engineering_checks=gate['total'],engineering_checks_passed=gate['passed'],",
            "engineering_checks=gate['total'],engineering_checks_passed=gate['passed'],engineering_reexecuted=False,frozen_repetition=True,repetition_index=plan['repetition_index'],")
        s=s.replace('V4第十六修订区域保持与前缘对正实测已完成','V4第十六修订冻结来源条件复测已完成')
        s=s.replace('完整工程{gate[\'passed\']}/{gate[\'total\']}','复用原完整工程{gate[\'passed\']}/{gate[\'total\']}（本轮未重执行）')
        p.write_text(s)
        p=tools/'report.py';s=p.read_text();needle="    for item in startup['cases']:"
        section="    intro+='<section class=\"card\"><h3>同源条件复测</h3><p>本例复用主轮已核对的2268项工程回执，本轮未重新执行工程测试；原初态、482份来源、模型与参数全部相同。它是同一初态的条件重复，不是新的独立case，不作墙钟提速比较。</p></section>'\n"
        p.write_text(s.replace(needle,section+needle))
        prepared.append((out,pair))
    gpu_text=subprocess.check_output(['ssh','-o','BatchMode=yes','fyp','nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits'],text=True)
    usage={int(s.split(',')[0]):[int(v.strip()) for v in s.split(',')[1:]] for s in gpu_text.splitlines()}
    required={1:8192+12288,4:8192+12288}
    assert all(usage[n][1]-usage[n][0]>=need and usage[n][2]<=20 for n,need in required.items()),usage
    capacity=dict(passed=True,initial_usage=usage,required_mib=required,
        allocation=[dict(output=str(o.relative_to(ROOT)),**p) for o,p in prepared],
        unrelated_processes_stopped=False,latency_comparison_valid=False)
    write(PRIMARY/'repetition_gpu_capacity.json',capacity)
    write(PRIMARY/'repetitions_execution.json',dict(status='running',planned=2,automatic_retry=False,
        outputs=[str(o.relative_to(ROOT)) for o,p in prepared],source_manifest_sha256=sha(C/'source_sha256.json')))
    def run(item):
        out,pair=item;write(out/'gpu_allocation.json',capacity)
        command=[str(PYTHON),str(C/'run.py'),'--mode','native','--output',str(out/'runs/kitchen20_12'),
            '--gate-receipt',str(PRIMARY/'engineering/engineering_gate.json'),
            '--gpu',str(pair['native']),'--semantic-gpu',str(pair['semantic'])]
        write(out/'kitchen20_12_launch.json',dict(command=command,attempt=1,automatic_retry=False,
            shared_gpu_admission='../../'+PRIMARY.name+'/repetition_gpu_capacity.json'))
        write(out/'execution_status.json',dict(status='running',cases=['kitchen20_12'],automatic_retry=False))
        with (out/'kitchen20_12_execution.log').open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(out/'kitchen20_12_process.json',dict(pid=process.pid,command=command,started_wall_s=time.time()))
            code=process.wait()
        row=dict(case='kitchen20_12',returncode=code,result_available=(out/'runs/kitchen20_12/native/kitchen20_12/result.json').exists(),automatic_retry=False)
        write(out/'kitchen20_12_execution_receipt.json',row)
        write(out/'execution_status.json',dict(status='finished',cases=[row],completed_results=int(row['result_available']),automatic_retry=False))
        return dict(output=str(out.relative_to(ROOT)),**row)
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(run,prepared))
    write(PRIMARY/'repetitions_execution.json',dict(status='finished',planned=2,results=results,automatic_retry=False,
        source_manifest_sha256=sha(C/'source_sha256.json')))
    print(json.dumps(results,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
