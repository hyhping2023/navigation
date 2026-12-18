"""Offline report for the matched task, including the first v5 attempt."""
import base64
from html import escape
import importlib.util
import json
import os
from pathlib import Path
import math

OUT=Path(__file__).resolve().parent
OLD=OUT.with_name('v5_memory_return_20261119')
spec=importlib.util.spec_from_file_location('memory_case_analysis',OLD/'analyze.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
read=audit.read


def source_layers(folder):
    return {r['original']:r['original_sha256'] for r in read(folder/'trial/scene_adaptation.json')['layers']}


def no_future_and_brakes(folder,record):
    case=folder/'trial/runs/kitchen20_12'
    leases=read(case/'native_lease_validation.json')
    assert leases['passed'] and leases['source_frames']==record['frames'] and leases['commands_filtered']==0
    assert read(case/'launcher_completion.json')['task_done']
    return dict(frames=leases['source_frames'],commands=record['moving_packets_with_brake_certificate'],
                native_lease_check=leases['passed'],camera_requests=record['camera_pose_audits'])


def recall_execution(folder):
    case = folder / 'trial/runs/kitchen20_12'
    linear_m = 0.0
    commands = 0
    seen = set()
    evidence = []
    last = None
    for line in (case/'decisions.jsonl').open():
        row = json.loads(line)
        tick = row['observation_time_s']
        if last and last['status'] == 'v5_travel_to_remembered_view':
            linear_m += abs(row['receiver_applied_vw'][0]) * (tick-last['observation_time_s'])
        if row['status'] == 'v5_travel_to_remembered_view' and abs(row['command_vw'][0]) > 0:
            commands += 1
        for event in row.get('v5', {}).get('events', []):
            key = (event['sequence'], event['event'])
            if key in seen:
                continue
            seen.add(key)
            item = dict(event, at_pose=row['estimated_pose_se2'])
            if event['event'] == 'memory_selected':
                item['straight_line_to_view_m'] = math.dist(event['viewpoint'], row['estimated_pose_se2'][:2])
            if 'confirmation_source_sequence' in event:
                seq = event['confirmation_source_sequence']
                assert event['source_sequence'] < seq <= event['sequence']
                receipts = list((case/'inference').glob(f'*{seq:06d}*.receipt.json'))
                if not receipts:
                    receipts = [f for f in (case/'inference').glob('*.receipt.json') if read(f)['sequence'] == seq and read(f)['category'] == row['goal_category']]
                assert any(read(f)['targets'] and read(f)['category']==row['goal_category'] for f in receipts)
            evidence.append(item)
        last = row
    return dict(linear_commands=commands, traveled_m_from_receiver=linear_m, events=evidence)


def main():
    display=['v4 最终版','v5 首次实验','v5 回到观察位']
    paths=[OLD/'reference',OLD,OUT]
    versions=['v4','v5_first','v5']
    videos=[OLD/'v4.webm',OLD/'v5.webm',OUT/'v5.webm']
    summaries={}
    checks={}
    rendered=[]
    figure=None
    for name,label,folder,video in zip(versions,display,paths,videos):
        record,route,case=audit.summarize(folder)
        assert record['goals']==['board','sink','board']
        assert record['practical_success'] == (len(record['legs']) == 3 and all(l['practical_success'] for l in record['legs']))
        for filename in ('setup_manifest.json','frozen_source_sha256.json','cases20_original.json'):
            assert (folder/'trial'/filename).read_bytes()==(OUT/'trial'/filename).read_bytes()
        assert source_layers(folder)==source_layers(OUT)
        result=read(case/'result.json')
        final=result['last_decision']['v4']
        record['last_arrival_check']=final.get('arrival')
        record['last_range_check']=final.get('range')
        record['applied_recovery_attempts']=final.get('recovery',{}).get('attempts')
        checks[name]=no_future_and_brakes(folder,record)
        record['recall_execution']=recall_execution(folder)
        summaries[name]=record
        validation=read(video.with_suffix('.validation.json'))
        assert validation['passed'] and validation['original_frames']==record['frames']
        encoded=base64.b64encode(video.read_bytes()).decode()
        rendered.append(f'<details><summary>{label} · {record["seconds"]:.1f} 仿真秒</summary>'
                        f'<video controls playsinline preload="metadata" src="data:video/webm;base64,{encoded}"></video></details>')
        if name=='v5':
            figure=audit.plot_map(case,route,record['final_objects'])
    latest=summaries['v5']
    data=dict(runs=summaries,motion_and_camera=checks,scene_layers_matched=len(source_layers(OUT)),
              initial_cases=1,repo_default='rgbd-v4final',
              loop_semantics='three independent native executions in one registered initial condition',
              region_probe=read(OLD/'region_route_probe.json'),return_position_probe=read(OUT/'observation_position_probe.json'),
              model_projection=read(OLD/'source_reprojection.json'),
              kinematic_route=read(OUT/'local_route_tracking.json'), static_return_views=read(OUT/'return_views/validation.json'), static_confirmation=read(OUT/'return_view_pair/validation.json'))
    (OUT/'comparison.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    rows=[]
    for key,label in zip(versions,display):
        record=summaries[key]
        for leg in record['legs']:
            current=leg['current_fix_s']
            reacquire='—' if current is None else f"{current-leg['start_s']:.1f}"
            rows.append(f"<tr><td>{label}</td><td>{leg['leg']+1}</td><td>{escape(leg['category'])}</td>"
                        f"<td>{leg['duration_s']:.1f}</td><td>{reacquire}</td><td>{leg['local_scan_frames']}</td>"
                        f"<td>{leg['exploration_transit_frames']}</td><td>{leg['memory_travel_frames']}</td>"
                        f"<td>{'通过' if leg['practical_success'] else '未通过'}</td></tr>")
    event_rows=[]
    for e in latest['events']:
        text={'memory_selected':'选择记忆观察位','current_target_acquired':'交给当前目标接近流程',
              'memory_view_unconfirmed':'观察位未确认','memory_route_invalidated':'路径失效',
              'memory_route_blocked':'路径受阻','memory_turn_blocked':'转向受阻',
              'replan_after_graph_correction':'图校正后重规划'}.get(e['event'],e['event'])
        event_rows.append(f"<li>{e['time_s']:.1f} 秒 · {escape(e['category'])} · {escape(text)}。"
                          f"历史来源为第 {e['source_sequence']} 帧。"
                          +(f"当前确认来源为第 {e['confirmation_source_sequence']} 帧。" if 'confirmation_source_sequence' in e else '')+"</li>")
    travel=latest['recall_execution']
    successful=sum(bool(l['practical_success']) for l in latest['legs'])
    sections=''.join(rendered)
    base_summary=summaries['v4']
    reference_note=(f"v4 对照在 {base_summary['seconds']:.1f} 秒结束于洗手台，未启动返回案板。这个对照无法给出返回段的提速比例。" if len(base_summary['legs'])<3 else '返回耗时来自同一起点的单次独立运行。')
    stills=[]
    labels=['退出时原朝向','原地朝记忆方向转向','回到旧观察位并面向案板']
    for caption,r in zip(labels,data['static_return_views']['rows']):
        image64=base64.b64encode((OUT/'return_views'/(r['view']+'.jpg')).read_bytes()).decode()
        stills.append(f'<figure><img alt="{caption}" src="data:image/jpeg;base64,{image64}"><figcaption>{caption}。案板检出 {r["targets"]} 个，掩码有效深度点 {sum(r["depth_points"])} 个。</figcaption></figure>')
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RGB-D v5 功能区记忆闭环</title><style>body{{max-width:1040px;margin:2rem auto;padding:0 1rem;color:#183539;font:16px/1.65 system-ui,sans-serif}}h1,h2{{line-height:1.25}}main{{overflow:auto}}td,th{{padding:.48rem .55rem;border-bottom:1px solid #c8d4d2;white-space:nowrap;text-align:left}}table{{border-collapse:collapse}}video,img{{width:100%;max-width:960px}}details{{margin:.7rem 0}}summary{{cursor:pointer}}a{{color:#176854}}</style>
<h1>RGB-D v5 功能区记忆闭环</h1>
<p>修订版的任务顺序为案板、洗手台、案板，实际启动 {len(latest['legs'])}/3 段。使用验收通过 {successful}/3 段，整例{'通过' if latest['practical_success'] else '未通过'}，共 {latest['seconds']:.1f} 仿真秒，接触 {latest['contacts']} 次。三次运行分别从同一个 case12 起点开始，各自使用同一物理会话连续转移。</p>
<h2>任务用时与搜索</h2><main><table><tr><th>版本</th><th>段</th><th>目标</th><th>段耗时/秒</th><th>首次当前定位/秒</th><th>局部扫描帧</th><th>探索行驶帧</th><th>记忆行驶帧</th><th>使用验收</th></tr>{''.join(rows)}</table></main>
<p>首次当前定位从该段开始计时，包含退出上一工作区的时间。其余三列分别统计控制器的局部扫描、语义探索行驶和记忆路径行驶状态。修订版在洗手台三次执行底盘恢复。194.3 秒测得前缘间距约 23.0 厘米，末次接近检查仍缺少当前盆体身份与居中确认，199.3 秒以 <code>nav3d_no_certified_progress</code> 停止，返回案板尚未启动。三组均使用 RTX 相机和 PhysX，表内时间均来自仿真时钟。{reference_note}</p>
<h2>返回时用到的记忆</h2><ul>{''.join(event_rows) or '<li>本例没有选择记忆观察位。</li>'}</ul>
<p>修订版在记忆行驶状态输出过 {travel['linear_commands']} 帧非零线速度。按底盘反馈速度对这些行驶状态的时间段积分，累计行驶 {travel['traveled_m_from_receiver']:.2f} 米。</p>
<img alt="v5 长期地图、估计轨迹与三个功能区的历史标注" src="data:image/png;base64,{figure}">
<p>底图来自最后一帧长期地图。叉号为带有效深度的功能区位置，箭头从过去实际看到物体的地点指向观察方向。三个运动阶段均保留原控制器的整车检查。</p>
<p>最终 v5 发出 {latest['requests']} 个当前 RGB 请求，其中 {latest['surveys']} 帧附带多类别 SAM3 普查，策略整合了 {latest['surveys_integrated']} 次。普通请求的模型耗时中位数为 {latest['ordinary_request_model_wall_median_s']:.2f} 墙钟秒，普查请求为 {latest['survey_request_model_wall_median_s']:.2f} 墙钟秒。原始掩码经同帧深度投影；无有效深度时记录观察位和方位。词表外检测依赖通用物体提示。</p>
<p>跨目标标注也有原始帧可核对。首次 v5 在第 30 帧寻找案板时检出了冰箱，517 个有效注册深度点给出地图坐标 (1.012, 3.231) 米。重投影与第 35 帧快照中的冰箱位置一致。<a href="../v5_memory_return_20261119/source_reprojection.json">查看投影记录</a></p>
<h2>首次实验为什么要改</h2><p>首次 v5 在 139.0 秒从洗手台一侧调用了 77.9 秒的案板标注，146.1 秒重新定位。它原地观察后找不到可达的正对停靠位，157.1 秒恢复预算耗尽。对同一时刻原地图的局部重算表明，回到原观察位有一条 1.25 米的通路。修订将这个实际见过目标的位置作为优先观察位。在同一张地图上用原路线控制器与理想差速运动学跟踪，走了 1.23 米，终点误差 1.42 厘米，转向后方位误差 3.8°。对 265 个非零候选指令逐一复核原整车和所有提前制动，均通过。复核只使用当时已确认的长期自由格和实测占据格。这里的运动学测试使用精确里程计，未执行物理仿真。<a href="local_route_tracking.json">路线跟踪数据</a></p>
<h2>在相同地图上单独检验观察方向</h2><p>取首次实验第 1390 帧的地图和第 779 帧的案板标注。用相同相机和场景在三个给定姿态各渲染一张新图，再独立调用 SAM3。图中绿色为本次案板掩码。该实验覆盖观察位的取景与测深，导航次数为零。</p><section style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:.6rem">{"".join(stills)}</section><p>在选出的旧观察位又独立拍摄两帧，各有 661、663 个有效案板深度点。按原检测间隔 0.5 秒送入停稳确认，第一帧等待，第二帧提交了新的案板三维定位。<a href="return_view_pair/validation.json">两次原始确认结果</a></p>
<h2>完整闭环视频</h2><p>每段均为 960×360、5 fps，左侧是当前 RGB，右侧拼接深度、已消费的 SAM 掩码、近期和长期地图。v5 长期图还显示因果语义标注。</p>{sections}
<p><a href="comparison.json">完整指标、各段观测来源与原始评分</a> · <a href="observation_position_probe.json">同地图观察位对照</a> · <a href="v5_tests.log">v5 回归检查</a></p></html>"""
    (OUT/'index.html').write_text(html)


if __name__=='__main__':
    main()
