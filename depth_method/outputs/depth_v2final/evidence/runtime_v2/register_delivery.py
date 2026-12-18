"""Record an independent candidate; preserve default, published and old results."""
from pathlib import Path
import datetime,hashlib,json
H=Path(__file__).resolve().parent;R=H.parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(H/'measurement_summary.json');gate=read(H/'full_engineering_gate.json');sources=read(H/'engineering_source_sha256.json')
assert all(sha(R/p)==s and sha(H/'engineering_source_snapshot'/p)==s for p,s in sources.items())
for name in ['preservation_final.json','browser_validation.json','manual_review.json']:
    assert read(H/name)['passed'],name
assert all(row['passed'] for row in read(H/'retained_inventory_metadata_check.json'))
assert read(H/'full_paired_map_replay.json')['passed']
assert m['replay_frames']==2581 and m['saved_maps']==520
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
entry=dict(revision=m['revision'],navigation_policy=m['navigation_policy'],
    status='component_optimization_complete_independent_realtime_and_native_actuation_unaccepted',
    scope='Independent explicit runtime candidate, component replay, startup/stress fixtures, eight zero-wheel native attempts; no new moving navigation.',
    config='depth_method/config/femto_depth_v2_runtime_execution_v2.json',
    report=str((H/'Runtime_Execution_Report.html').relative_to(R)),report_sha256=sha(H/'Runtime_Execution_Report.html'),
    source_manifest=str((H/'engineering_source_sha256.json').relative_to(R)),
    runtime_source_files=m['runtime_source_files'],test_source_files=m['test_source_files'],
    engineering_gate=gate,initial_strict_gate='1556/1557; blocked-driver7updates below original10; retained',
    replay_frames=2581,saved_maps=520,all_frame_geometry_and_ages_equal=True,all_valid_depth_pixels_used=True,
    paired_component_metrics=m['combined'],startup_s=[r['ready_wall_s'] for r in m['startup']['trials']],
    stress_trials=3,stress_seconds_each=60,automatic_retry=False,
    stress_p99_ms=[r['interval_p99_ms'] for r in m['stress']['trials']],control_timing_thresholds_changed=False,
    original_sample_valid_s=.12,original_feedback_valid_s=.2,original_p99_limit_ms=150.,
    native_engine_attempts=8,new_native_navigation=0,new_model_calls=0,
    native_attempts_scope='zero commands only; all prior errors retained, no navigation scores',
    backend_clock_multiplicity_root_cause_proven=False,native_driver_acceptance=False,
    independent_execution_channel=True,complete_fresh_local_fast_recertifier=False,incremental_tiles=False,
    physical_driver_connected=False,cooperative_engine_thread_only=True,real_time_accepted=False,
    stable_v18_tuning_stopped=True,old_v18_scores_counted_as_new=False,
    defaults_changed=False,protected_assets=read(H/'preservation_final.json')['protected_assets'],updated_utc=now)
registry=R/'depth_method/depth_v2_runtime_execution_development_selection.json'
registry.write_text(json.dumps(entry,ensure_ascii=False,indent=2)+'\n')
ordinary=m['combined']['ordinary'];rebuild=m['combined']['rebuild']
paragraph=(f'- 2026-11-07用户授权继续运行时优化，独立候选 `{m["revision"]}`，导航v18及其旧三次通过保持冻结。新增原租约门后的执行短通道、引擎线程协作驱动、2项全像素原生投影缓存、有界后台归档与4线程纯历史投影，原120毫秒样本/200毫秒反馈/斜坡/提前制动不变。旧三段2581帧/520保存地图逐格一致；10次重建中位{rebuild["old"]["median"]:.2f}→{rebuild["new"]["median"]:.2f}秒，普通帧约{ordinary["new"]["median"]*1000:.1f}毫秒，组件配对而非整例提速。三次新工作进程8.32～9.62秒在原20秒内就绪；682～685字节短消息提前4.4～5.4毫秒，不续期原采集时间。三次60秒控制长测P99约272/264/273毫秒、550毫秒窗口最低3/4/3次，原150毫秒/至少10次要求未改，实时仍未通过。初次1556/1557与最终{gate["passed"]}/{gate["total"]}全检和全部失败保留，无同步豁免。8次零指令原生启动含时钟检查及诊断，均不计导航；两个PhysicsScene存在但回调scene_path均0，重复计时根因未证明，最新结果见报告。{m["runtime_source_files"]}运行/{m["test_source_files"]}测试来源冻结，新运动导航0/新模型0；协作驱动仍受引擎OS线程卡顿影响，实机写轮、完整最新观测局部快速再认证与增量瓦片未验收。7默认、12/17原核心、44旧批次、126/20/18保护资产及旧v18/v1文件元数据保持。')
start='<!-- depth-runtime-execution-20261107:begin -->';end='<!-- depth-runtime-execution-20261107:end -->'
for name,prefix in [('AGENTS.md','depth_method/'),('README.md','depth_method/'),('depth_method/README.md','')]:
    p=R/name;text=p.read_text()
    links=f' [本轮报告]({prefix}outputs/depth_v2_runtime_execution_20261107_v2/Runtime_Execution_Report.html)；[独立登记]({prefix}depth_v2_runtime_execution_development_selection.json)。'
    block=start+'\n'+paragraph+links+'\n'+end
    if start in text:
        a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+block+text[b:]
    else:
        first,rest=text.split('\n',1);text=first+'\n\n'+block+'\n'+rest
    p.write_text(text)
receipt=dict(status=entry['status'],revision=m['revision'],report=entry['report'],report_sha256=entry['report_sha256'],
    registry=str(registry.relative_to(R)),registry_sha256=sha(registry),source_files=len(sources),
    engineering_passed=gate['passed'],engineering_total=gate['total'],replay_frames=2581,saved_maps=520,
    new_native_navigation=0,new_model_calls=0,native_zero_attempts=8,real_time_accepted=False,completed_utc=now)
(H/'delivery_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
state=read(H/'task_state.json');state.update(updated_utc=now,status=entry['status'],native_probes='8zero-only attempts, all archived',
    validation=dict(final_full=f'{gate["passed"]}/{gate["total"]}, unchanged strict gates',parallel_replay='2581frames/520maps exact',
        cold_workers='3/3 ready within original20s',stress='3/3 timing failed, no expired nonzero writes',preservation='passed',browser='passed'),
    remaining=['Host/control long pauses unresolved; original strict timing gate fails',
        'Native engine counter/writer still unaccepted; see all zero-only attempts',
        'Full current-frame local fast recertification and incremental tiles remain future implementation',
        'No physical driver/watchdog or moving native acceptance'],
    next=['Do not tune stablev18; resolve host/native writer and current-frame latency before moving navigation'])
(H/'task_state.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(receipt))
