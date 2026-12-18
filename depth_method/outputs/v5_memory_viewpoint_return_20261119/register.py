"""Register physical executions after checking reports, source identities and native audits."""
from pathlib import Path
import hashlib
import json
from tempfile import NamedTemporaryFile

out = Path(__file__).resolve().parent
old = out.with_name('v5_memory_return_20261119')
root = out.parents[2]
parents = [old/'reference', old, out]
registry = root/'classroom_scene/current_evaluation.json'
key = 'latest_v5_memory_return_evaluation'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = Path(f.name)
        f.write(content)
    name.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o664)
    name.replace(path)


def encoded(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False)+'\n').encode()


def main():
    data = read(out/'comparison.json')
    browser = read(out/'browser_validation.json')
    assert browser['passed'] and browser['html_sha256'] == digest(out/'index.html')
    frozen = read(out/'trial/frozen_source_sha256.json')
    binding = read(out/'trial/v5_binding.json')
    assert digest(root/'depth_method/scripts/run_v5.py') == binding['launcher_sha256']
    assert all(digest(root/'depth_method/rgbd_v5'/file) == sha for file, sha in binding['files'].items())
    assert 'Ran 12 tests' in (out/'v5_tests.log').read_text() and (out/'v5_tests.log').read_text().strip().endswith('OK')
    additions = {}
    for (label,record), path in zip(data['runs'].items(), parents):
        base = path/'trial'
        local = base/'runs/kitchen20_12'
        for directory in (base/'frozen_source',local/'source_snapshot'):
            assert all(digest(directory/f) == sha for f,sha in frozen.items())
        assert all(digest(root/f) == sha for f,sha in read(base/'protected_before.json').items())
        assert read(local/'native_lease_validation.json')['passed']
        assert digest(local/'adapted_native_runner.py') == read(local/'compatibility_source.json')['adapted_sha256']
        result = read(local/'result.json')
        assert result['semantic_calls'] == record['requests']
        assert result['complete_navigation_executions'] == 1 and not result['GT_pose_or_scene_geometry_input_to_policy']
        if label!='v4':
            assert all(digest(base/'frozen_source/depth_method/rgbd_v5'/f) == sha
                       for f,sha in read(base/'v5_binding.json')['files'].items())
        additions[label]=dict(path=str(local.relative_to(root)),result_sha256=digest(local/'result.json'),
                              seconds=record['seconds'],semantic_calls=record['requests'],
                              survey_requests=record['surveys'],practical_legs=[l['practical_success'] for l in record['legs']],
                              practical_success=record['practical_success'],outcome=record['outcome'],contacts=record['contacts'])
    total = sum(r['semantic_calls'] for r in additions.values())
    static_calls = sum(data[k]['independent_new_rgb_requests'] for k in ('static_return_views','static_confirmation'))
    assert static_calls == 5 and data['static_confirmation']['rows'][-1]['accepted']
    assert data['kinematic_route']['static_braking_passed']
    entry = dict(independent_static_model_requests=static_calls,report=str((out/'index.html').relative_to(root)),base='rgbd-v4final',
                 base_initial_case='kitchen20_12',goals=['board','sink','board'],runs=additions,
                 acceptance='practical_success',surveys_included_in_rgb_requests=True)
    state = read(registry)
    if key in state:
        assert state[key] == entry
    else:
        state[key]=entry
        state['navigation_runs'] += len(additions)
        state['corrected_scene_navigation_runs'] += len(additions)
        state['semantic_model_calls'] += total
        atomic(registry,encoded(state))
    notes=root/'AGENTS.md'
    marker='<!-- depth-v5-memory-return-20261119:begin -->'
    if marker not in notes.read_text():
        r=additions['v5']
        addition=(f'\n\n{marker}\n## v5 功能区长期语义记忆（2026-11-19）\n\n'
                  f'- 独立 v5 在 rgbd-v4final（v38 guarded offset）上增加巡航多类别 SAM3.1 检测、关键帧锚定的语义地图和历史观察位导航。'
                  f'入口为 `depth_method/scripts/run_v5.py`。默认导航版本仍为 rgbd-v4final。\n'
                  f'- 同一个 case12 起点，案板→洗手台→案板。独立执行 v4 对照、首次 v5 和修订 v5 三次。'
                  f'修订版各段使用验收为 {r["practical_legs"]}，终态 `{r["outcome"]}`，耗时 {r["seconds"]:.1f} 仿真秒，接触 {r["contacts"]} 次。'
                  f'本轮 {total} 次导航 RGB 语义请求；多提示词普查按请求单列。原任务与历史结果保留。\n'
                  f'- 首次 v5 的返回段在 139.0 秒使用历史标注，146.1 秒重新确认案板，最终未能从洗手台侧停靠。修订版整例止于洗手台，返回段未启动。第 1390 帧原地图的局部实验从真实观察位取得两张新 RTX 图并提交新的三维定位；共 {static_calls} 次独立静态模型请求。\n'
                  f'- [三次完整视频、使用验收、定位与搜索时序]({entry["report"]})。'
                  f'12项v5回归通过，三组实际非零运动原生回放通过。覆盖单一场景、同会话转移。\n'
                  '<!-- depth-v5-memory-return-20261119:end -->\n')
        atomic(notes,notes.read_bytes()+addition.encode())
    note=dict(passed=True,registry_key=key,report_sha256=browser['html_sha256'],parent_source_files=len(frozen),
              overlay= binding,actual_runs=len(additions),rgb_semantic_requests=total,
              accumulated_runs=state['navigation_runs'],accumulated_model_requests=state['semantic_model_calls'])
    atomic(out/'delivery_receipt.json',encoded(note))
    print(json.dumps(note,ensure_ascii=False))


if __name__ == '__main__':
    main()
