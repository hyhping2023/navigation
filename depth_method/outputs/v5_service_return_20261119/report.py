"""Build the report from the actual three-leg job and baseline receipts."""
import base64
from collections import Counter
import hashlib
from html import escape
import importlib.util
import json
from pathlib import Path

out=Path(__file__).resolve().parent
root=out.parents[2]
old=out.with_name('v5_memory_viewpoint_return_20261119')
read=lambda p:json.loads(p.read_bytes())
spec=importlib.util.spec_from_file_location('nav_results',out.with_name('v5_memory_return_20261119')/'analyze.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
same=read(old/'comparison.json')['runs']['v5']
record,route,case=audit.summarize(out)
assert record['goals']==same['goals']
for name in ('setup_manifest.json','frozen_source_sha256.json','cases20_original.json'):
    assert (out/'trial'/name).read_bytes()==(old/'trial'/name).read_bytes()
video=out/'actual.webm'
sensor=read(video.with_suffix('.validation.json'))
lease=read(case/'native_lease_validation.json')
assert sensor['passed'] and lease['passed'] and record['frames']==sensor['original_frames']==lease['source_frames']
assert sensor['video_sha256']==hashlib.sha256(video.read_bytes()).hexdigest()
states={}
events=[]
travel=0.
last=None
for line in (case/'decisions.jsonl').open():
    d=json.loads(line)
    for ev in d['v5']['events']:
        if ev not in events:
            assert ev['source_sequence']<=ev['sequence']<=d['observation_sequence']
            if ev.get('from_service'):
                assert ev['service_sequence']<ev['sequence']
            events.append(ev)
    if last and last['status']=='v5_travel_to_remembered_view':
        travel+=abs(d['receiver_applied_vw'][0])*(d['observation_time_s']-last['observation_time_s'])
    if d['status']=='arrived_rgbd_confirmed':
        states[d['leg']]=dict(category=d['goal_category'],sim_s=d['observation_time_s'],source=d['v4']['target_track'].get('source_sequence'),
                              gap=d['v4']['range'].get('front_gap_m'),arrival=d['v4']['arrival'])
    last=d
bench=read(out/'survey_benchmark.json');replay=read(out/'replay.json')
result=read(case/'result.json')
vals=dict(version='v5 service-side recall',run=record,observed_arrivals=list(states.values()),recall_events=events,
          receiver_memory_travel_m=travel,replay=replay,benchmark=bench,baseline_report='../'+old.name+'/index.html',
          leases=lease['nonzero_commands_by_stage'], camera_requests=record['camera_pose_audits'],
          terminal_status=last['status'],terminal_category=last['goal_category'],terminal_stage=last['stage'],
          terminal_last_arrival=last['v4']['arrival'],terminal_recovery=last['v4']['recovery']['attempts'])
(out/'results.json').write_text(json.dumps(vals,ensure_ascii=False,indent=2)+'\n')
names={'board':'案板','sink':'洗手台','fridge':'冰箱'}
success=sum(l['practical_success'] for l in record['legs'])
h=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v5 功能区往返优化</title><style>body{max-width:960px;margin:2rem auto;padding:0 1rem;font:16px/1.65 system-ui;color:#203333}table{border-collapse:collapse}td,th{text-align:left;padding:.45rem;border-bottom:1px solid #dae2df}video{width:100%}</style>',
   '<h1>v5 功能区往返优化</h1>',f'<p>同一 case12 起点，案板→洗手台→案板。使用验收通过 {success}/3 段，整例{"通过" if record["practical_success"] else "未通过"}。耗时 {record["seconds"]:.1f} 仿真秒，接触 {record["contacts"]} 次。终态 <code>{escape(record["outcome"])}</code>。</p>',
   '<table><tr><th>版本</th><th>段</th><th>目标</th><th>段耗时</th><th>使用验收</th></tr>']
for label,run in [('上次修订',same),('本次优化',record)]:
    for i,goal in enumerate(run['goals']):
        leg=next((s for s in run['legs'] if s['leg']==i),None)
        duration='—' if leg is None else f'{leg["duration_s"]:.1f} 秒'
        passed='未启动' if leg is None else '通过' if leg['practical_success'] else '未通过'
        h.append(f'<tr><td>{label}</td><td>{i+1}</td><td>{names[goal]}</td><td>{duration}</td><td>{passed}</td></tr>')
h.extend(['</table><h2>停车与返回</h2>',
          '<p>洗手台停车确认可在当前测得间距 24 厘米内启动，原有目标身份、居中、停稳和整车认证继续生效。巡航标注与最近一次成功到达的进入位、停靠位和朝向分别保存。暂时无路的观察位在通行地图、出发格或定位图发生变化时重新规划。</p>',
          f'<p>本次实际触发 {sum(e["event"]=="memory_selected" for e in events)} 次记忆选点。按底盘反馈积分，记忆行驶状态累计移动 {travel:.2f} 米。详细历史帧和重新定位时刻见<a href="results.json">逐段结果</a>。</p>',
          f'<p>独立回放上次的历史地图，保留第 708 帧的成功方向，同时采用第 779 帧更新的物体位置，规划出 {replay["path_m"]:.2f} 米路线。上次失败轨迹有 {len(replay["former_sink_additional_stop_opportunities"])} 个接近帧满足新的距离窗口和原有观测条件。回放没有执行运动。</p>',
          f'<h2>普查耗时</h2><p>同卡同图的 8 组 SAM 对照，复用图像编码前后中位数分别为 {bench["old_median_s"]:.3f} 和 {bench["new_median_s"]:.3f} 墙钟秒，各标签、掩码和分数完全一致。本次闭环实际发出 {record["requests"]} 次 RGB 语义请求，包含 {record["surveys"]} 次普查。<a href="survey_benchmark.json">配对数据</a></p>',
          '<h2>实际闭环视频</h2><p>左侧 RGB，右侧同一时刻可用的深度、SAM3、近期地图与长期地图。960×360，5 fps。</p>',
          '<video controls playsinline preload="metadata" src="data:video/webm;base64,'+base64.b64encode(video.read_bytes()).decode()+'"></video>',
          '<p><a href="../'+old.name+'/index.html">上次闭环及对照</a> · <a href="replay.json">历史状态回放</a> · <a href="unit.log">回归检查</a></p></html>'])
(out/'index.html').write_text('\n'.join(h))
print(vals['terminal_status'],success,travel)
