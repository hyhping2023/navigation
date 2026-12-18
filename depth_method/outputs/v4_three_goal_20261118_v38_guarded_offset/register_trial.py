"""Record the extended experiment without counting it as an original suite case result."""
from hashlib import sha256
import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
DESTINATION = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_guarded_offset_20261118_v1'
CASE = DESTINATION / 'runs/kitchen20_12'
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v38-guarded-offset'
REGISTRY = ROOT / 'classroom_scene/current_evaluation.json'
NOTES = ROOT / 'AGENTS.md'
KEY = 'latest_v38_guarded_offset_three_goal_evaluation'
read = lambda path: json.loads(path.read_text())
sha = lambda path: sha256(path.read_bytes()).hexdigest()
rel = lambda path: str(path.relative_to(ROOT))


def atomic(path, data):
    temp = path.with_name(path.name + '.three_goal_pending')
    with temp.open('xb') as stream:
        stream.write(data)
    temp.replace(path)


def main():
    result = read(CASE / 'result.json')
    trial = read(OUTPUT / 'chain_validation.json')
    report = read(OUTPUT / 'report_content_receipt.json')
    browser = read(OUTPUT / 'browser_validation.json')
    prompt = read(OUTPUT / 'prompt_runtime_validation.json')
    offset = read(OUTPUT / 'offset_runtime_validation.json')
    status = read(OUTPUT / 'status.json')
    metadata = read(CASE / 'admission_receipt.json')
    assert status['status'] == 'result_written' and status['navigation_launches'] == 1
    assert status['owned_launchers_exited'] and status['process_returncode'] == 0
    assert report['passed'] and browser['passed'] and prompt['passed']
    assert trial['task_passed'] == report['task_passed']
    assert sha(OUTPUT / 'index.html') == browser['html_sha256'] == report['html_sha256']
    assert sha(CASE / 'result.json') == trial['result_sha256'] == report['result_sha256']
    assert sha(OUTPUT / 'run_sim62_three.py') == metadata['goal_dispatch_adapter_sha256']
    assert sha(CASE / 'adapted_native_runner.py') == read(CASE / 'compatibility_source.json')['adapted_sha256']
    assert REGISTRY.read_bytes() == (DESTINATION / 'registration_before.json').read_bytes()
    assert metadata['engineering_all_checks_passed'] and metadata['original_engineering_checks'] == 2671
    sources = read(DESTINATION / 'frozen_source_sha256.json')
    assert sources == read(CANDIDATE / 'source_sha256.json') and len(sources) == 566
    for root in (CANDIDATE / 'source', DESTINATION / 'frozen_source', CASE / 'source_snapshot'):
        assert all(sha(root / path) == digest for path, digest in sources.items())
    held = read(DESTINATION / 'protected_before.json')
    assert all(sha(ROOT/path) == digest for path, digest in held.items())
    before = read(REGISTRY)
    assert KEY not in before
    names = {'board': '案板', 'sink': '洗手台', 'fridge': '冰箱'}
    current = dict(before)
    current[KEY] = dict(
        report=rel(OUTPUT/'index.html'), path=rel(DESTINATION), policy=result['policy_revision'],
        policy_variant=offset['variant'], offset_plans=offset['plans'], final_offset_stop=offset['final_offset_stop'],
        fridge_prompt=prompt['prompt'], semantic_threshold=prompt['threshold'],
        fridge_prompt_receipt=rel(OUTPUT/'prompt_runtime_validation.json'),
        base_initial_case='kitchen20_12', derived_chain=True,
        planned_goals=trial['planned'], dispatched_goals=trial['dispatched'], arrived_goals=trial['arrived'],
        acceptance_basis='practical_success', task_passed=trial['task_passed'],
        per_goal_practical=trial['per_goal_practical'],
        original_strict_success=trial['original_strict_success'], outcome=result['outcome'],
        continuous_handover_checks_passed=trial['passed'], runtime_audits_passed=report['runtime_audits_passed'],
        seconds=result['sim_seconds'], frames=result['frames'], semantic_calls=result['semantic_calls'],
        contacts=len(result['contacts']), completed_results=1)
    current.update(navigation_runs=before['navigation_runs']+1,
                   corrected_scene_navigation_runs=before['corrected_scene_navigation_runs']+1,
                   semantic_model_calls=before['semantic_model_calls']+result['semantic_calls'])
    notes = NOTES.read_bytes()
    arrivals = '、'.join(f"{names[goal]} {r['time_s']:.1f}秒" for goal, r in trial['arrivals'].items()) or '无'
    review = trial['final_goal_trace'].get('relocalization_review')
    failure_notes = ''
    if review:
        goal = names[trial['final_goal_trace']['category']]
        failure_notes = (f"- {goal}段 {review['first_tracking_rejection_s']:.1f} 秒首次拒绝 RGB-D 位姿更新，"
                         f"{len(review['recovery_attempts'])}次停稳恢复未建立定位参考。"
                         f"本段{review['semantic_requests']}次语义请求，"
                         f"{review['requests_with_target_mask']}次返回目标掩码。\n")
    first = prompt['first_detection']
    first_note = f"，首次在{first['time_s']:.1f}秒检出" if first else ''
    acquired = prompt['coarse_target_bound']
    acquisition_note = f"，{acquired['time_s']:.1f}秒确认三维位置" if acquired else ''
    addition = f'''

<!-- depth-v38-guarded-offset-three-goal-20261118:begin -->
## v38 阶段二受阻偏置停靠闭环（2026-11-18）

- 原case12起点追加冰箱目标。冻结v38策略、评分、场景、相机与运动认证照原条件，新增调度仅调用原目标切换入口。前两段上限240仿真秒，第三段从洗手台确认后另有120仿真秒。沿用单一PhysX会话和实测地图。
- 单例运行配置把冰箱提示词替换为 `{prompt['prompt']}`，固定阈值 {prompt['threshold']:.2f}。{prompt['fridge_requests']}次冰箱请求中{prompt['fridge_positive_responses']}次返回掩码{first_note}{acquisition_note}。证据见 `{rel(OUTPUT/'prompt_runtime_validation.json')}`。
- 降级变体为 `{offset['variant']}`，阶段二选点、实际前进与单列物理评分见 `{rel(OUTPUT/'offset_runtime_validation.json')}`。
- 单次实际执行终态 `{result['outcome']}`，共{result['sim_seconds']:.1f}仿真秒，确认到达{len(trial['arrived'])}/3（{arrivals}），{len(result['contacts'])}次接触。原实用验收{int(trial['task_passed'])}/1，原严格评分{int(trial['original_strict_success'])}/1。连续交接核验见 `{rel(OUTPUT/'chain_validation.json')}`。
{failure_notes}- 本例{result['frames']}帧、{result['semantic_calls']}次导航SAM。累计{current['navigation_runs']}次实际导航／{current['semantic_model_calls']}次导航SAM。扩展任务单列登记，原始case12结果继续用于原任务。原2671项冻结工程回执复用。
- [完整实跑HTML]({rel(OUTPUT/'index.html')}) 内嵌960×360、5 fps完整视频和实际RGB。场景材质、因果观测和运动核验详见实际归档 `{rel(CASE)}`。
<!-- depth-v38-guarded-offset-three-goal-20261118:end -->
'''
    assert b'depth-v38-guarded-offset-three-goal-20261118:begin' not in notes
    registry_text = (json.dumps(current, ensure_ascii=False, indent=2) + '\n').encode()
    atomic(REGISTRY, registry_text)
    atomic(NOTES, notes + addition.encode())
    assert NOTES.read_bytes().startswith(notes)
    delivery = dict(passed=True, task_passed=trial['task_passed'], acceptance_basis='practical_success',
                    report_sha256=report['html_sha256'], result_sha256=trial['result_sha256'],
                    source_files=len(sources), held_registry_inputs=len(held),
                    navigation_runs=current['navigation_runs'], semantic_model_calls=current['semantic_model_calls'])
    atomic(OUTPUT / 'delivery_receipt.json', (json.dumps(delivery, indent=2) + '\n').encode())
    print(json.dumps(delivery))


if __name__ == '__main__':
    main()
