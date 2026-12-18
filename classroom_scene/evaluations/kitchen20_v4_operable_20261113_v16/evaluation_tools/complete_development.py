from pathlib import Path
import hashlib,json,os,re,subprocess,time
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
AGG=OUT.with_name(OUT.name+'_stability')
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v16'
read=lambda p:json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
began=time.monotonic()
while not (AGG/'registration_receipt.json').exists():
    if time.monotonic()-began>14400:raise TimeoutError('Combined cohort not registered')
    time.sleep(5)
summary=read(AGG/'stability_summary.json')
registration=read(AGG/'registration_receipt.json')
assert registration['passed']
folders=[OUT,OUT.with_name(OUT.name+'_repeat_01'),OUT.with_name(OUT.name+'_repeat_02'),AGG]
reports={}
for folder in folders:
    receipt=read(folder/'delivery_receipt.json')
    artifacts=receipt.get('artifacts_sha256')
    if artifacts is None:
        artifacts={'index.html':receipt['report_sha256'],'browser_validation.json':receipt['browser_sha256']}
    bad=[n for n,h in artifacts.items() if sha(folder/n)!=h]
    assert receipt['passed'] and not bad,(folder.name,bad)
    reports[folder.name]=dict(passed=True,artifact_hashes=len(artifacts))
baseline=read(OUT/'protected_artifact_baseline.json');hashes=read(C/'source_sha256.json')
assert len(hashes)==482 and all(sha(C/'source'/n)==v for n,v in hashes.items())
assert all(sha(ROOT/n)==v for n,v in baseline['map_and_suite_sha256'].items())
assert sha(ROOT/'depth_method/final_selection.json')==baseline['official_depth']
assert sha(ROOT/'our_method/final_selection.json')==baseline['official_radar']
selection=read(ROOT/'depth_method/v4_development_selection.json')
assert selection['candidate']==summary['revision']=='rgbd-v4-target-centered-dev-v16'
assert selection['completed_navigation_results']==3 and selection['v4_successes']==summary['new_task_successes']
env=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
verify=subprocess.run([str(ROOT/'our_method/.venv/bin/python'),str(ROOT/'depth_method/scripts/run_v4.py'),'--mode','verify'],cwd=ROOT,env=env,capture_output=True,text=True)
(AGG/'final_entry_verify.log').write_text(verify.stdout+verify.stderr)
assert verify.returncode==0
new=summary['new_task_successes'];strict=sum(r['strict'] for r in summary['runs']);practical=sum(r['practical'] for r in summary['runs']);collisions=sum(r['collisions'] for r in summary['runs'])
seconds=[r['sim_seconds'] for r in summary['runs']]
lost=[read(folder/'startup_validation.json')['cases'][0]['total_tracking_loss_frames'] for folder in folders[:3]]
pose_cm=[100*read(folder/'startup_validation.json')['cases'][0]['max_position_error_m_evaluation_only'] for folder in folders[:3]]
link=str(AGG.relative_to(ROOT))+'/index.html'
label='同一转移初态三次通过' if summary['passed'] else '同一转移初态三次未全部通过'
current=(f'- **当前开发选中dev-v16（2026-11-13，{label}）**：482份冻结来源，9项进场联合朝向回归，完整2268/2268工程检查通过（同步适用2264/2264），四项未使用独立控制检查本轮也全执行通过；旧时序失败保留，不据单轮认定实时。相同case12案板→洗手台主轮及两次冻结复测分别{seconds[0]}／{seconds[1]}／{seconds[2]}仿真秒，新前缘对正合同{new}/3、原实用{practical}/3、原严格{strict}/3、接触{collisions}例、失跟{sum(lost)}帧。复测仅复用主轮匹配工程门，未调参或重试；三次仍只有1个初态，不能推及20例。复测二65.5～66.2秒实际触发8帧联合朝向状态（4帧非零小角速度），顺利完成案板进场；来源、全部非零与提前制动回放、原始RGB工作面与实体几何、实际合同及离线浏览器全部通过。首次完整停稳观测保持引用，24秒／24厘米内两份当前深度完成交接，不重复SAM重锁，语义时间不刷新；原阶段三24秒／35厘米与全部定位、碰撞、制动及评分门保持。地图、速度及单目标120秒／双目标240秒／启动45秒保持。最大事后位置误差分别'+ '／'.join(f'{x:.2f}' for x in pose_cm)+'厘米，失跟0不代表定位精度验收。dev-v15的2/3及旧失败原样保留。[三次完整视频／SAM／点云／近期与长期地图]('+link+')。默认rgbd-v2final／雷达v8final不变，实时、硬件、机械臂及其余初态稳定性未验收。')
p=ROOT/'AGENTS.md';s=p.read_text()
# Literal matching avoids treating the Markdown stars as regex operators.
lines=s.splitlines()
indices=[i for i,line in enumerate(lines) if line.startswith('- **当前开发选中dev-v16')]
assert len(indices)==1
lines[indices[0]]=current
p.write_text('\n'.join(lines)+'\n')
work=read(OUT/'work_state.json');work.update(current='All three source reports and combined report delivered and registered; final integrity passed',complete=True,new_task_successes=new,old_strict=strict,old_practical=practical,collisions=collisions,report=link,remaining=[])
write(OUT/'work_state.json',work)
receipt=dict(passed=True,scope='final_frozen_development_and_delivered_evidence_integrity',reports=reports,
    source_files=482,source_manifest_sha256=sha(C/'source_sha256.json'),protected_assets=len(baseline['map_and_suite_sha256']),
    official_releases_unchanged=True,entry_verify_passed=True,new_task_successes=new,completed_runs=3,
    unique_initial_cases=1,strict=strict,practical=practical,collisions=collisions,lost_frames=lost,
    maximum_position_error_cm_post_run_only=pose_cm,sim_seconds=seconds,report=link,
    stable_on_one_repeated_case=summary['passed'],real_time_accepted=False,hardware_accepted=False,arm_operation_validated=False)
write(AGG/'completion_integrity.json',receipt)
print(json.dumps({k:v for k,v in receipt.items() if k!='reports'},ensure_ascii=False),flush=True)
