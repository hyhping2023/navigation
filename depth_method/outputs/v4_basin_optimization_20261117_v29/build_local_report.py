"""Preserve the v29 failed native experiment with self-contained evidence."""
import base64,hashlib,html,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_sink03_v29_local_20261117_r1/runs/kitchen20_03'
read=lambda p:json.loads(p.read_text())
def data(p,mime):return 'data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode()
def main():
    rows=[json.loads(s) for s in (CASE/'decisions.jsonl').open()];result=read(CASE/'result.json')
    native=read(CASE/'native_lease_validation.json') if (CASE/'native_lease_validation.json').exists() else dict(passed=False,pending=True)
    runtime=read(CASE/'actual_runtime_validation.json');media=read(OUT/'local_r1_actual.validation.json')
    samples=[316,361,424,866];sheet=Image.new('RGB',(1280,790),(13,23,35));draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    for i,seq in enumerate(samples):
        r=rows[seq];sources=[s['sequence'] for s in r['v4']['semantic_sources'] if s.get('accepted')]
        src=max(sources);rgb=np.array(Image.open(CASE/'rgb'/f'{src:06d}.png').convert('RGB'))
        with np.load(CASE/'inference'/f'{src:06d}.response.npz') as z:
            for mask in z['masks']:rgb[mask]=(rgb[mask]*.45+np.array([0,255,230])*.55).astype(np.uint8)
        x,y=640*(i%2),395*(i//2);sheet.paste(Image.fromarray(rgb).resize((640,360)),(x,y+35))
        draw.text((x+8,y+2),f'Actual decision {seq/10:.1f}s | consumed image {src/10:.1f}s',font=font,fill='white')
        draw.text((x+8,y+19),f'Formal target: {r["v4"]["target_track"]["source_sequence"]} | {r["status"]}',font=font,fill=(255,205,100))
    figure=OUT/'local_r1_failure_evidence.jpg';sheet.save(figure,quality=88)
    metric=[r for r in rows if r['v4']['target_track'].get('source_sequence') is None and
            r['v4']['target_track'].get('current_identity_measurement',{}).get('complete') and
            r['v4']['target_track'].get('current_identity_measurement',{}).get('valid')]
    lost=sum(not r['tracking']['tracked'] for r in rows)
    warmup=read(OUT/'navigation_renderer/body_pose_audit_failure.json')
    poses=[read(p) for p in (OUT/'navigation_renderer').glob('*.pose_audit.json')]
    assert all(r['passed'] and r['checked_descendants']==138 for r in poses)
    checks=dict(actual_runtime=runtime['passed'],native_lease_replay=native.get('passed'),native_lease_pending=native.get('pending',False),
        archived_frames=len(rows),causal_map_integrated_frames=native.get('source_frames'),
        nonzero_commands=sum(native.get('nonzero_commands_by_stage',{}).values()),
        media_causal_alignment=media['passed'],delivered_robot_pose_requests=len(poses),all_delivered_robot_poses_passed=True,
        maximum_world_matrix_error=max(r['max_world_matrix_error'] for r in poses),
        startup_fabric_sync_failure_preserved=True,startup_max_error=warmup['max_world_matrix_error'])
    (OUT/'local_report_evidence.json').write_text(json.dumps(dict(checks=checks,
        metric_uncommitted_frames=len(metric),first_metric_uncommitted_time_s=metric[0]['observation_time_s'],
        tracking_lost_frames=lost,observed_target_commits=0,success=False),indent=2)+'\n')
    def esc(v):return html.escape(str(v))
    gate=read(OUT/'engineering_01/engineering_gate.json')
    navtext='通过' if native.get('passed') else ('进行中' if native.get('pending') else '失败')
    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v29 盆体局部实验：失败记录</title>
<style>body{{margin:0;background:#0b1320;color:#e4edf6;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:28px 20px}}h1{{font-size:28px}}h2{{margin-top:34px}}.card{{background:#152334;padding:18px;border-radius:12px;margin:16px 0}}.bad{{color:#ffb59d}}.ok{{color:#8fe3c5}}video,img{{width:100%;height:auto;background:black;border-radius:8px}}button{{background:#24425e;color:white;border:0;padding:9px 14px;margin:4px;border-radius:6px;cursor:pointer}}table{{border-collapse:collapse;width:100%;table-layout:fixed}}td,th{{overflow-wrap:anywhere;padding:10px;border-bottom:1px solid #34465b;text-align:left}}a{{color:#94d8ff}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}small{{color:#b0bfd0}}</style>
<main><h1>v29 盆体定位与无前缘接近：局部实跑失败</h1>
<p class="bad">原 case03 洗手池，94.6 秒以 nav3d_relocalization_failed 结束。到达 0/1，接触 0；没有完成 1.5 米观察检查点。此版本停止重复试验，后续用独立 v30 修复首次目标确认调度。</p>
<div class="card"><table><tr><th>实际执行</th><th>结果</th></tr><tr><td>冻结版本 / 场景</td><td>v29 / sink-facing-arrival-20261116</td></tr><tr><td>运行环境</td><td>Isaac Lab 3.0 / Isaac Sim 6.2 PhysX + RTX；WFOV 512×512、120°×120°</td></tr><tr><td>帧 / SAM / 失跟</td><td>{result['frames']} / {result['semantic_calls']} / {lost} 帧</td></tr><tr><td>完整工程检查</td><td>{gate['passed']}/{gate['total']}，原测试保留</td></tr><tr><td>实际运行合同 / 全部原生提前制动回放</td><td>{'通过' if runtime['passed'] else '失败'} / {navtext}</td></tr><tr><td>新观察检查点 / 阶段 3 前进</td><td>0 / 0 帧</td></tr></table></div>
<h2>失败链条</h2><p>从 {metric[0]['observation_time_s']:.1f} 秒开始，完整盆体检测和同帧深度已经可用，但正式目标仍为空。共有 {len(metric)} 个控制帧处于“有完整度量观测、尚未提交正式目标”的状态。探索路线在到点后只输出一帧停止，下一帧又开始下一段，无法形成原本要求的停稳双帧确认。机器人随后继续探索、转离洗手池，最终定位失败。事后最大位置误差为 {runtime['posthoc_position_error_max_m']*100:.2f} 厘米；定位融合尚未修复，真值不进入策略。</p>
<p>这次问题发生在首次目标建立与探索路线的交接，尚未走到无前缘近距控制，不能据此评价后者的到达精度。新版本让首次完整有效盆体观测先停车，并释放旧探索路线；原停稳双帧仍负责建立正式目标。没有新增数值阈值。</p>
<img src="{data(figure,'image/jpeg')}" alt="四个真实时刻的原始观测及当时已消费的 SAM 盆体掩码；正式目标始终为空">
<h2>完整真实视频：RGB + 深度、SAM、近期与长期二维地图</h2><p>视频为本轮实际机器人运动，960×360、5 fps，94.8 秒，直接内嵌。SAM 小窗使用其原始图像并显示来源时间；地图仅使用该帧之前已存在的快照。视频末尾包括终止帧展示。</p>
<video id="replay" controls preload="metadata" playsinline src="{data(OUT/'local_r1_actual.webm','video/webm')}"></video>
<div><button onclick="seek(31.6)">31.6 秒：有度量观测</button><button onclick="seek(36.1)">36.1 秒：短暂停车</button><button onclick="seek(42.3)">42.3 秒：又一次短暂停车</button><button onclick="seek(86.6)">86.6 秒：失跟</button></div>
<h2>盆体识别的独立局部对照</h2><p>固定提示对照中，原 77 张洗手池图像用 sink basin 检出 29 张，black container 检出 57 张。选定后再生成的 12 个可停放视角，black container 全部检出实际盆体，最低分 0.701，最少 662 个关联深度点。它们是静态感知检查，不能计作导航成功，也不代表广泛场景识别率。</p>
<h2>场景与证据边界</h2><p>金属材质沿用原修正场景，26 项绑定和 39 份 shader 网络由独立场景检查核对。交付的 {len(poses)} 次相机请求各检查 138 个整机后代矩阵，全部通过，最大误差 {checks['maximum_world_matrix_error']:.3g}。启动阶段 Fabric 尚未同步的一次姿态检查失败单独保留，未作为相机输出交付。</p>
<p>移除前缘约束后的盆体到达定义是当前图像居中并保持近距；台面前缘平行仍应单独报告。本次没有到达事件，不计作任何新到达或对正成功。默认策略仍为 v17。实时性、硬件与广泛稳定性尚未验收。</p>
<p>完整运行合同遍历 {len(rows)} 帧；原生回放重建 {native.get('source_frames','待完成')} 份有定位观测的因果地图，并检查全部 {checks['nonzero_commands']} 个非零指令及其全部提前制动。失跟帧保留零指令，未伪造新定位或地图。</p>
<details><summary>检查回执摘要</summary><pre>{esc(json.dumps(checks,ensure_ascii=False,indent=2))}</pre></details>
<p><a href="../v4_basin_local_20261117_v28/index.html">v28 局部诊断与旧视频</a> · <a href="../v4_basin_optimization_20261118_v30/index.html">v30 后续优化报告</a> · <a href="local_report_evidence.json">本报告数据</a> · <a href="goal_trial_ledger.json">本目标执行计数</a></p>
<small>单例失败完整保留。候选修改与后续执行不覆盖本轮冻结来源、原始日志或评分。</small></main>
<script>function seek(t){{let v=document.getElementById('replay');v.currentTime=Math.min(t,v.duration||t);v.play()}}</script></html>'''
    (OUT/'index.html').write_text(report)
    print(json.dumps(dict(report=str(OUT/'index.html'),bytes=len(report.encode()),checks=checks)))


if __name__=='__main__':main()
