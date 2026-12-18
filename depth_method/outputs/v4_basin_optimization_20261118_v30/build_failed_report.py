"""Self-contained actual v30 trial and cropped-identity failure evidence."""
import base64,html,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_sink03_v30_local_20261118_r1/runs/kitchen20_03'
read=lambda p:json.loads(p.read_text())
def data(p,m):return 'data:'+m+';base64,'+base64.b64encode(p.read_bytes()).decode()
def main():
    failure=read(OUT/'failure_analysis.json');runtime=read(CASE/'actual_runtime_validation.json')
    result=read(CASE/'result.json');native=read(CASE/'native_lease_validation.json')
    rows=[json.loads(s) for s in (CASE/'decisions.jsonl').open()]
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    figure=Image.new('RGB',(1280,395),(13,23,35));draw=ImageDraw.Draw(figure)
    for i,seq in enumerate([805,875]):
        rgb=np.array(Image.open(CASE/'rgb'/f'{seq:06d}.png').convert('RGB'))
        with np.load(CASE/'inference'/f'{seq:06d}.response.npz') as z:
            for mask in z['masks']:rgb[mask]=(rgb[mask]*.45+np.array([0,255,230])*.55).astype(np.uint8)
        figure.paste(Image.fromarray(rgb).resize((640,360)),(640*i,35))
        draw.text((640*i+8,4),f'Actual v30 source {seq/10:.1f}s | '+('last complete geometry' if seq==805 else 'current partial identity; 4206 depth points'),font=font,fill='white')
    picture=OUT/'complete_and_partial.jpg';figure.save(picture,quality=90)
    pose=read(CASE/'operable_geometry_eval_only.json')['final_score']
    audits=[read(p) for p in (OUT/'navigation_renderer').glob('*.pose_audit.json')]
    assert all(a['passed'] and a['checked_descendants']==138 for a in audits)
    metal=read(CASE.parents[1]/'metal_material_source_audit.json');assert metal['passed']
    e=next(r for r in failure['examples'] if r['geometry_age_s']>1)
    records=''.join(f'<tr><td>{r["time_s"]:.1f}s</td><td>{r["geometry_source_time_s"]:.1f}s / {r["geometry_age_s"]:.1f}s</td><td>{r["current_identity_source"]/10:.1f}s / {r["identity_age_s"]:.1f}s</td><td>{r["partial_depth_points"]}</td><td>{r["gap_m"]*100:.2f}cm</td><td>{r["center_error"]*100:.2f}%</td><td>{r["old_eligible"]}</td></tr>' for r in failure['examples'])
    digest=hashlib.sha256((OUT/'local_r1_actual.webm').read_bytes()).hexdigest()
    doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>v30 盆体接近实跑：重观测完成，停车确认失败</title>
<style>body{{margin:0;background:#0b1320;color:#e3edf7;font:16px/1.7 system-ui}}main{{max-width:1120px;margin:auto;padding:28px 18px}}h1{{font-size:28px}}h2{{margin-top:30px}}.card{{background:#152336;padding:18px;border-radius:12px;margin:16px 0}}.bad{{color:#ffb69f}}video,img{{width:100%;height:auto;background:black;border-radius:8px}}table{{border-collapse:collapse;table-layout:fixed;width:100%;font-size:14px}}td,th{{padding:9px;border-bottom:1px solid #33465e;text-align:left;overflow-wrap:anywhere}}.scroll{{overflow-x:auto}}.scroll table{{min-width:780px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#97d8ff}}button{{padding:9px 13px;margin:4px;background:#254563;color:white;border:0;border-radius:6px;cursor:pointer}}small{{color:#b6c5d5}}</style>
<main><h1>v30：1.5 米重观测有效，最后的裁切确认仍阻塞</h1><p class="bad">原 case03 完整执行一次，120 秒以 experiment_timeout 结束，到达 0/1，接触 0。没有自动重试。本版本不追加重复，后续使用独立候选继续修正。</p>
<div class="card"><table><tr><th>项目</th><th>实际结果</th></tr><tr><td>原环境</td><td>Lab 3.0 / Sim 6.2 PhysX + RTX；修正场景 sink-facing-arrival-20261116；WFOV 512×512、120°×120°</td></tr><tr><td>帧 / SAM / 失跟</td><td>1201 / 241 / {sum(not r['tracking']['tracked'] for r in rows)}</td></tr><tr><td>完整工程检查</td><td>2592/2592，通过回执 engineering_06；此前间歇失败保留，不代表实时性通过</td></tr><tr><td>因果地图 / 全部非零制动回放</td><td>1201 帧 / {sum(native['nonzero_commands_by_stage'].values())} 指令，通过；无过滤</td></tr><tr><td>阶段二检查点后的前进 / 阶段三前进</td><td>{runtime['sink_stage2_forward_after_checkpoint']} / {runtime['sink_stage3_forward_frames']} 帧</td></tr><tr><td>事后最大位置误差</td><td>{runtime['posthoc_position_error_max_m']*100:.2f} 厘米，定位融合未修改</td></tr></table></div>
<h2>已经跨过的两个交接点</h2><p>31.1 秒首次完整有效盆体观测触发制动，31.3 秒停稳；31.5 / 32.0 秒停稳对建立正式目标，32.1 秒选出观察位。45.4 秒在距粗目标 1.5147 米处停稳面向盆体，46.1 秒用 45.5 / 46.0 秒新观测重建目标，未消耗恢复预算。随后实际进入接近并到达约 20 厘米间距。观察距离包含原路线终点容差，不能说严格进入了 ≤1.5000 米圆盘。</p>
<h2>为何近在眼前仍不能确认</h2><p>完整盆体几何最后来自 80.5 秒。继续靠近后，盆体下部触碰画面边界；当前部分掩码仍能确认同一盆体，注册深度充足。到达函数却把几何来源年龄当作身份年龄，要求旧完整几何始终 ≤1 秒；停车确认还按同一个旧几何编号计数，难以获得两个来源。因此当前身份在更新，终点仍不合格。</p>
<p>例如 {e['time_s']:.1f} 秒，当前身份来源 {e['current_identity_source']/10:.1f} 秒、关联深度 {e['partial_depth_points']} 点，实测间距 {e['gap_m']*100:.2f} 厘米，中心误差 {e['center_error']*100:.2f}%，旧到达判定仍为 False。本轮共有 {failure['partial_current_identity_near_center_frames']} 帧满足“当前部分身份、近距、居中”的观测条件；这不是新版已经到达的反事实成绩。</p>
<img src="{data(picture,'image/jpeg')}" alt="80.5秒完整盆体参考与87.5秒当前部分盆体身份，后者仍有4206个关联深度点">
<div class="scroll"><table><tr><th>当前时刻</th><th>完整几何时刻 / 年龄</th><th>身份时刻 / 年龄</th><th>关联点</th><th>间距</th><th>中心误差</th><th>旧到达合格</th></tr>{records}</table></div>
<h2>停放角度也未通过</h2><p>事后物理前缘偏角为 {abs(pose['independent_front_yaw_error_rad'])*180/np.pi:.2f}°，真实机身到工作区间距 {pose['physical_body_to_workarea_gap_m']*100:.2f} 厘米。靠近并居中不能当作停正。独立新候选将当前盆体三维面法线用于阶段二停靠位规划，并在停靠位停稳、面朝目标后再交给最终精调。</p>
<p>来源时效也将分开：当前身份与深度沿用原时效，完整几何保留原来源时间，使用既有同任务目标记忆范围，不因裁切重新计算偏移中心。停车确认累计真实身份观测编号。案板分支、真实障碍、原机身余量和全部提前制动检查保持。</p>
<h2>完整真实视频，右侧含深度 / SAM / 近期与长期地图</h2><p>本轮实际运动，960×360、5 fps、120.2 秒，直接内嵌。SAM 使用其原始图像并显示来源年龄；地图不引用未来快照。</p>
<video id="replay" controls preload="metadata" playsinline src="{data(OUT/'local_r1_actual.webm','video/webm')}"></video><div><button onclick="seek(31.1)">首次停车</button><button onclick="seek(45.4)">观察位</button><button onclick="seek(81.1)">近距裁切</button><button onclick="seek(89.8)">身份更新仍不能确认</button><button onclick="seek(119.8)">末段</button></div>
<h2>来源与边界</h2><p>531 份冻结来源；{len(audits)} 次交付相机请求各检查 138 个整机后代，全部通过。最大矩阵误差 {max(a['max_world_matrix_error'] for a in audits):.3g}；金属材质的原层、绑定与 shader 参数保持。启动 Fabric 未同步的姿态失败尝试单列保留，不作为交付相机输出。</p>
<p>离线三维法线和同地图路线探针没有执行新动作；不能替代闭环。原严格 / 实用 / 前缘成绩保持。本轮无新稳定性结论，默认仍 v17；实时性、硬件、机械臂和广泛场景未验收。同步推理暂停物理，不将墙钟耗时当作实机控制速度。</p>
<details><summary>检查摘要</summary><pre>{html.escape(json.dumps(dict(runtime_passed=runtime['passed'],native_replay_passed=native['passed'],native_source_frames=native['source_frames'],nonzero_commands=sum(native['nonzero_commands_by_stage'].values()),video_sha256=digest),indent=2))}</pre></details>
<p><a href="../v4_basin_optimization_20261117_v29/index.html">v29 完整失败记录</a> · <a href="failure_analysis.json">本轮失败证据</a> · <a href="engineering_attempts.json">完整工程检查各次结果</a></p><small>这是一轮固定版本的完整失败记录，不把检查点完成计作整例通过。</small></main><script>function seek(t){{const v=document.getElementById('replay');v.currentTime=Math.min(t,v.duration||t);v.play()}}</script></html>'''
    (OUT/'index.html').write_text(doc)
    print(json.dumps(dict(bytes=len(doc.encode()),report=str(OUT/'index.html'))))

if __name__=='__main__':main()
