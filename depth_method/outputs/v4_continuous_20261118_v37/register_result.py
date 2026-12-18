"""Register this verified actual case and increment the navigation ledger once."""
from hashlib import sha256
import json
import math
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
DESTINATION = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v37_20261118_v1'
CASE = DESTINATION / 'runs/kitchen20_12'
REGISTRY = ROOT / 'classroom_scene/current_evaluation.json'
NOTES = ROOT / 'AGENTS.md'
REPORT = OUTPUT / 'index.html'
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v37'
BASELINE = ROOT / 'depth_method/outputs/v4_architecture_cleanup_20261118_v37'
REVISION = 'rgbd-v4-target-centered-dev-v37'
rel = lambda p: str(p.relative_to(ROOT))
read = lambda p: json.loads(p.read_text())
digest = lambda p: sha256(p.read_bytes()).hexdigest()


def atomic(path, data):
    pending = path.with_name(path.name + '.v37_pending')
    with pending.open('xb') as stream:
        stream.write(data)
    pending.replace(path)


def write(path, value):
    atomic(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def main():
    state = read(OUTPUT / 'status.json')
    assert state['status'] == 'result_written' and state['navigation_launches'] == 1
    assert state['owned_launchers_exited']
    runtime = read(CASE / 'actual_runtime_validation.json')
    scores = read(CASE / 'scoring_eval_only.json')
    result = read(CASE / 'result.json')
    gate = read(DESTINATION / 'engineering/frozen_policy_gate.json')
    browser = read(OUTPUT / 'browser_validation.json')
    report = read(OUTPUT / 'report_content_receipt.json')
    assert report['runtime_audits_passed'] and browser['passed'] and report['passed']
    assert report['acceptance_basis'] == 'practical_success' and report['task_passed'] == scores['practical_success']
    assert browser['html_sha256'] == report['html_sha256'] == digest(REPORT)
    assert result['policy_revision'] == REVISION and result['complete_navigation_executions'] == 1
    assert gate['passed'] == gate['total'] == 2665
    assert state['process_returncode'] == 0
    assert REGISTRY.read_bytes() == (DESTINATION / 'registration_before.json').read_bytes()
    assert NOTES.read_bytes() == (OUTPUT / 'AGENTS.before.md').read_bytes()
    prior = read(REGISTRY)
    assert prior['selected_navigation_policy'] == 'rgbd-v4-target-centered-dev-v17'

    held = read(DESTINATION / 'protected_before.json')
    for name, hexdigest in read(BASELINE / 'protected_before.json').items():
        if name not in ('AGENTS.md', 'classroom_scene/current_evaluation.json'):
            assert name not in held or held[name] == hexdigest
            held[name] = hexdigest
    sources = read(DESTINATION / 'frozen_source_sha256.json')
    for name, hexdigest in sources.items():
        held[rel(CANDIDATE / 'source' / name)] = hexdigest
        held[rel(DESTINATION / 'frozen_source' / name)] = hexdigest
        held[rel(CASE / 'source_snapshot' / name)] = hexdigest
    for name, hexdigest in held.items():
        assert digest(ROOT / name) == hexdigest, name

    archive_keys = ['latest_evaluation', 'latest_navigation_evaluation', 'latest_single_case_report']
    current = dict(prior)
    for key in archive_keys:
        archive = 'before_v37_transfer12_20261118_' + key
        assert archive not in prior
        current[archive] = prior[key]
    latest = dict(path=rel(DESTINATION), report=rel(REPORT), policy=REVISION,
                  generation='rgbd-v4', suite=prior['selected_suite'], cases=['kitchen20_12'],
                  scene_revision_at_execution=prior['scene_revision'],
                  scores_apply_to_corrected_scene=True, renderer='isaacsim_rtx',
                  runtime='Isaac Lab 3.0 / Isaac Sim 6.2 PhysX', completed_results=1,
                  distinct_initial_cases=1, new_distinct_initial_cases=0,
                  outcome=result['outcome'], sim_seconds=result['sim_seconds'], frames=result['frames'],
                  semantic_calls=result['semantic_calls'], collisions=len(result['contacts']),
                  acceptance_basis='practical_success', task_passed=scores['practical_success'],
                  source_completed=bool(result['leg_results']),
                  second_leg_started=(result['last_decision'] or {}).get('leg', 0) > 0,
                  original_task_scoring_preserved=scores,
                  max_posthoc_position_error_m=runtime['posthoc_position_error_max_m'],
                  engineering_full_total=gate['total'], engineering_full_passed=gate['passed'],
                  engineering_all_checks_passed=gate['all_checks_passed'],
                  policy_source_files=len(sources), default_final_policy_changed=False,
                  real_time_accepted=False, hardware_accepted=False)
    current.update(latest_evaluation=latest, latest_navigation_evaluation=latest,
                   latest_single_case_report=rel(REPORT), latest_optimized_candidate=REVISION,
                   navigation_runs=prior['navigation_runs'] + 1,
                   corrected_scene_navigation_runs=prior['corrected_scene_navigation_runs'] + 1,
                   semantic_model_calls=prior['semantic_model_calls'] + result['semantic_calls'])
    for key in ('selected_navigation_policy', 'final_navigation_release', 'report', 'latest_complete_report'):
        assert current[key] == prior[key]

    distances = []
    for leg in runtime['arrivals']:
        geometry = leg['independent_unchanged_station_geometry']
        name = '案板' if leg['category'] == 'board' else '洗手台'
        gap_cm = geometry['physical_body_to_workarea_gap_m'] * 100
        yaw_deg = math.degrees(geometry['independent_front_yaw_error_rad'])
        distances.append(f"{name} {leg['time_s']:.1f} 秒（间距 {gap_cm:.2f} 厘米，前缘偏角 {yaw_deg:.2f}°）")
    details = '、'.join(distances)
    line = f'，到达明细为 {details}' if details else ''
    notes = f'''

<!-- depth-v37-continuous-transfer-20261118:begin -->
## v37 原 case12 连续闭环（2026-11-18）

- 按用户要求执行一次原案板 → 洗手台任务，使用冻结 v37、Isaac Lab 3.0 / Isaac Sim 6.2 PhysX、RTX 与原 WFOV。终止状态为 `{result["outcome"]}`，共 {result["sim_seconds"]:.1f} 仿真秒{line}，接触 {len(result["contacts"])} 次。主结论采用原任务实用评分 {int(scores["practical_success"])}/1，原任务严格评分 {int(scores["strict_success"])}/1。
- 连续交接保持原物理状态、图坐标、先验和深度历史。洗手台阶段二六次停车重接均沿用停车计划 1，异常恢复计费 0 次。22 个实测深度续跟来源独立重算一致。首次 RTX 启动姿态同步异常已留档，随后交付的相机请求通过逐帧整机核验。
- 本次 {result["frames"]} 帧、{result["semantic_calls"]} 次导航 SAM。累计 {current["navigation_runs"]} 次导航、{current["semantic_model_calls"]} 次导航 SAM。工程 2665/2665 回执与 564 份冻结来源匹配。现场相机整机变换、原材质、因果地图及非零运动提前制动通过核验。默认策略为 v17。
- [本次完整 HTML]({rel(REPORT)}) 含实际 RGB、深度、SAM 与近期／长期地图的 960×360、5 fps 视频。桌面与移动端离线全片播放和跳转通过。原始结果、评分及审计在 `{rel(CASE)}/`。结论限于该单例静态仿真。
<!-- depth-v37-continuous-transfer-20261118:end -->
'''
    previous_notes = NOTES.read_bytes()
    write(OUTPUT / 'preservation_validation.json', dict(
        passed=True, protected_files_checked=len(held), prior_evaluation_archived=rel(DESTINATION / 'registration_before.json'),
        default_policy=current['selected_navigation_policy'], existing_AGENTS_bytes_retained=True))
    write(REGISTRY, current)
    atomic(NOTES, previous_notes + notes.encode())
    assert NOTES.read_bytes().startswith(previous_notes)
    assert all(digest(ROOT / n) == h for n, h in held.items())
    receipt = dict(passed=True, report=rel(REPORT), case=rel(CASE), navigation_runs=current['navigation_runs'],
                   navigation_SAM_calls=current['semantic_model_calls'], report_sha256=digest(REPORT),
                   result_sha256=digest(CASE / 'result.json'), registry_sha256=digest(REGISTRY),
                   acceptance_basis='practical_success', task_passed=scores['practical_success'],
                   runtime_contract_passed=runtime['passed'])
    write(OUTPUT / 'delivery_receipt.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
