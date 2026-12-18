"""Compare the two independently frozen v5 runs of the same three-goal case."""
import base64
import hashlib
import importlib.util
import json
from html import escape
from pathlib import Path

out = Path(__file__).resolve().parent
previous = out.with_name('v5_service_return_20261119')
spec = importlib.util.spec_from_file_location('metrics', out.with_name('v5_memory_return_20261119')/'analyze.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
def read(p):
    return json.loads(p.read_bytes())
def link(text, path):
    assert (out/path).exists(), path
    return f'<a href="{escape(path)}">{escape(text)}</a>'

before = read(previous/'results.json')
record, _, case = metrics.summarize(out)
for name in ('setup_manifest.json','frozen_source_sha256.json','cases20_original.json'):
    assert (out/'trial'/name).read_bytes() == (previous/'trial'/name).read_bytes()
frozen = read(out/'trial/v5_binding.json')
old_frozen = read(previous/'trial/v5_binding.json')
assert [k for k in frozen['files'] if frozen['files'][k] != old_frozen['files'][k]] == ['policy.py']
brakes = read(case/'native_lease_validation.json')
sensor = read(out/'actual.validation.json')
video = (out/'actual.webm').read_bytes()
assert sensor['passed'] and brakes['passed'] and record['frames'] == sensor['original_frames'] == brakes['source_frames']
assert sensor['video_sha256'] == hashlib.sha256(video).hexdigest()
assert record['goals'] == before['run']['goals']
events = []
memory_events = []
arrivals = []
last = None
memory_m = 0.
for line in (case/'decisions.jsonl').open():
    d = json.loads(line)
    for e in d['v5']['events']:
        if e not in memory_events:
            assert e['source_sequence'] <= e['sequence'] <= d['observation_sequence']
            memory_events.append(e)
    for e in d['v4']['transfer_observation'].get('events',[]):
        if e['event'] == 'remembered_entry_reoccupied' and e not in events:
            assert e['service_sequence'] < e['source_sequence'] <= e['sequence'] <= d['observation_sequence']
            events.append(e)
    if last and last['status']=='v5_travel_to_remembered_view':
        memory_m += abs(d['receiver_applied_vw'][0])*(d['observation_time_s']-last['observation_time_s'])
    if d['status'] == 'arrived_rgbd_confirmed':
        arrivals.append(dict(goal=d['goal_category'],leg=d['leg'],sim_s=d['observation_time_s'],
                             gap=d['v4']['range'].get('front_gap_m'),arrival=d['v4']['arrival']))
    last = d
evidence = dict(run=record,observed_arrivals=arrivals,memory_events=memory_events,entry_events=events,
                actual_memory_travel_m=memory_m,terminal_status=last['status'],terminal_stage=last['stage'],
                terminal_category=last['goal_category'],terminal_arrival=last['v4']['arrival'],
                terminal_recovery=last['v4']['recovery']['attempts'])
(out/'results.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
names = {'board':'案板','sink':'洗手台','fridge':'冰箱'}
h = ['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v5 案板往返闭环</title><style>body{max-width:960px;margin:2rem auto;padding:0 1rem;color:#203333;font:16px/1.65 system-ui}td,th{text-align:left;padding:.45rem;border-bottom:1px solid #dae2df}table{border-collapse:collapse}video{width:100%}</style><h1>v5 案板往返闭环</h1>']
success = sum(l['practical_success'] for l in record['legs'])
h.append(f'<p>同一 case12 起点，连续执行案板→洗手台→案板。最新修订通过 {success}/3 段使用验收，共 {record["seconds"]:.1f} 仿真秒，接触 {record["contacts"]} 次。终态 <code>{escape(record["outcome"])}</code>。</p>')
h.append('<h2>三次修订的使用验收</h2><table><tr><th>修订</th><th>首次案板</th><th>洗手台</th><th>返回案板</th></tr>')
baseline = read(out.with_name('v5_memory_viewpoint_return_20261119')/'comparison.json')['runs']['v5']
for title,run in [('优化前',baseline),('保留成功进入位',before['run']),('复用已回到的进入位',record)]:
    row = []
    for i in range(3):
        s = next((l for l in run['legs'] if l['leg']==i),None)
        label='未启动' if s is None else f'{"通过" if s["practical_success"] else "未通过"}，{s["duration_s"]:.1f} 秒'
        row.append(f'<td>{label}</td>')
    h.append('<tr><td>'+title+'</td>'+''.join(row)+'</tr>')
h.append('</table><p>表内时间从该段开始计。使用验收沿用原场景评分。</p>')
h.append('<h2>记忆与当前观察</h2><p>目标位置随巡航更新，成功进入位置和停车朝向另存。洗手台采用 24 厘米的实测停车确认上沿。暂时无路的观察位会随机器人位置和地图变化重新规划。</p>')
h.append('<p>前一轮返回案板已到达原进入位附近并重新识别案板，阶段二仍重新选位，最终耗尽恢复预算。本次在同一实例、旧进入位和当前停稳深度前缘均确认后，直接使用原阶段二对正流程。后续运动和到达均由实时控制器执行。</p>')
probe = read(out/'previous_entry.json')
h.append(f'<p>前一轮第 {probe["decision_sequence"]} 帧，机器人离原进入位 {100*probe["current_to_service_entry_m"]:.2f} 厘米，重新测到的案板与地图相差 {100*probe["confirmed_to_remembered_object_m"]:.2f} 厘米。用当时最近一份栅格重算，原规划器的 {probe["candidate_count"]} 个居中候选中有 {probe["candidate_clear_count"]} 个通过位置余量检查。'+link('历史地图复算','previous_entry.json')+'</p>')
h.append(f'<p>本次沿记忆路线实测移动 {memory_m:.2f} 米，触发进入位复用 {len(events)} 次。')
if events:
    e=events[0]
    h.append(f'复用发生在 {e["time_s"]:.1f} 秒，旧停车来源为第 {e["service_sequence"]} 帧，当前定位来源为第 {e["source_sequence"]} 帧。')
h.append('</p>')
bench=read(previous/'survey_benchmark.json')
h.append(f'<h2>语义普查成本</h2><p>本轮有 {record["requests"]} 次实际语义请求，含 {record["surveys"]} 次巡航普查。8 张图的同卡、同图对照中，SAM 普查请求处理耗时中位数从 {bench["old_median_s"]:.3f} 降至 {bench["new_median_s"]:.3f} 墙钟秒，各标签、掩码与分数逐项一致。闭环结果仅覆盖本场景。</p>')
h.append('<h2>完整闭环视频</h2><p>左侧为 RGB，右侧为对应时刻的深度、SAM 和近期、长期二维地图。960×360，5 fps。</p>')
h.append('<video controls playsinline preload="metadata" src="data:video/webm;base64,'+base64.b64encode(video).decode()+'"></video>')
h.append('<p>'+' · '.join(link(t,p) for t,p in [
    ('本轮逐段记录','results.json'),('前一轮闭环','../'+previous.name+'/index.html'),
    ('配对普查耗时','../'+previous.name+'/survey_benchmark.json'),('运动复核','trial/runs/kitchen20_12/native_lease_validation.json'),
    ('回归检查','unit.log')])+'</p></html>')
(out/'index.html').write_text('\n'.join(h))
print(record['outcome'],success,events)
