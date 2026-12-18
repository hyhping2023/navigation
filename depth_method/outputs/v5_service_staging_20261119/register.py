"""Register this derived case separately from the frozen v4 final and ordinary case12."""
import hashlib
import json
from pathlib import Path
import tempfile

out=Path(__file__).resolve().parent
root=out.parents[2]
case=out/'trial/runs/kitchen20_12'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(value)
        name=Path(f.name)
    name.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o664)
    name.replace(path)
def dump(value):return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode()
def main():
    proof=read(out/'results.json');stats=proof['run']
    source=read(out/'trial/v5_binding.json')
    checks=read(case/'native_lease_validation.json')
    human=read(out/'browser.json');assert human['passed'] and sha(out/'index.html')==human['html_sha256']
    assert checks['passed'] and checks['source_frames']==stats['frames'] and not checks['commands_filtered']
    assert len(stats['handovers'])==len(stats['legs'])-1
    assert stats['contacts']==len(read(case/'result.json')['contacts'])
    for file,digest in source['files'].items():
        assert sha(out/'trial/frozen_source/depth_method/rgbd_v5'/file)==digest
    assert sha(root/'depth_method/scripts/run_v5.py')==source['launcher_sha256']
    for name,digest in read(out/'trial/protected_before.json').items():assert sha(root/name)==digest
    assert stats['requests']==read(case/'result.json')['semantic_calls']
    registered=root/'classroom_scene/current_evaluation.json';registry=read(registered)
    key='latest_v5_service_staging_evaluation'
    entry=dict(report=str((out/'index.html').relative_to(root)),case='kitchen20_12',goals=stats['goals'],
               frames=stats['frames'],semantic_calls=stats['requests'],surveys=stats['surveys'],
               contacts=stats['contacts'],seconds=stats['seconds'],outcome=stats['outcome'],
               practical_success=stats['practical_success'],per_dispatched_goal=[l['practical_success'] for l in stats['legs']],
               policy_sha256=source['files']['policy.py'],navigation_runs=1,matched_survey_benchmark_images=8)
    if key in registry:assert registry[key]==entry
    else:
        registry[key]=entry;registry['corrected_scene_navigation_runs']+=1
        registry['navigation_runs']+=1;registry['semantic_model_calls']+=stats['requests']
        write(registered,dump(registry))
    notes=root/'AGENTS.md'
    marker='<!-- v5-service-staging-20261119:begin -->'
    if marker not in notes.read_text():
        text=f"""

{marker}
## v5 返回成功进入位的阶段二交接

- 当前观测确认同一目标和前缘，且已停在旧进入位容差内时，继续原阶段二对正和接近。原地连续确认及整机运动检查保持。
- 原 case12 起点连续案板→洗手台→案板，实际 {stats['seconds']:.1f} 仿真秒，各已调度段使用验收为 {entry['per_dispatched_goal']}，终态 `{stats['outcome']}`，接触 {stats['contacts']} 次。{stats['requests']} 次实际导航语义请求，沿用上一轮同实现的 8 张旧 RGB 配对性能对照。[完整视频、独立验收与原始数据]({entry['report']})。默认仍为 rgbd-v4final。
<!-- v5-service-staging-20261119:end -->
"""
        write(notes,notes.read_bytes()+text.encode())
    write(out/'delivery.json',dump(dict(registered=key,report_sha256=sha(out/'index.html'),run=entry)))
main()
