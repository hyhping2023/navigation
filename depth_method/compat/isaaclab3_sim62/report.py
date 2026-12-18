"""Create a standalone Chinese report with reduced-resolution embedded videos."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import html
import json
from pathlib import Path
import subprocess
import numpy as np


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def uri(path, mime):
    return f'data:{mime};base64,'+base64.b64encode(path.read_bytes()).decode()


def encode(folder):
    import imageio_ffmpeg
    target=folder/'report_640x360_5fps.webm'
    if not target.exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-threads','1',
            '-framerate','10','-i',str(folder/'rgb/%06d.png'),'-vf','fps=5,scale=640:360',
            '-c:v','libvpx-vp9','-threads','2','-deadline','realtime','-cpu-used','6','-crf','36','-b:v','0','-pix_fmt','yuv420p',str(target)],check=True)
    return target


def summarize(folder, case):
    result=read(folder/'result.json')
    if result is None:
        return dict(case=case['case'],renderer=read(folder/'run_config.json',{}).get('renderer'),
            valid_navigation=False,failure=read(folder/'failure.json',{'reason':'No result receipt'}))
    scoring=read(folder/'scoring_eval_only.json',{})
    geometry=read(folder/'operable_geometry_eval_only.json',{})
    decisions=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
    stages={}
    for row in decisions:stages.setdefault(str(row.get('stage')),row['observation_time_s'])
    positions=np.load(folder/'states_eval_only.npy')
    xy0=positions[0,1:3];angle0=positions[0,4]
    rotation=np.array([[np.cos(angle0),-np.sin(angle0)],[np.sin(angle0),np.cos(angle0)]])
    errors=[]
    for row in decisions:
        pose=row.get('estimated_pose_se2')
        if pose is None:continue
        i=int(np.argmin(abs(positions[:,0]-row['observation_time_s'])))
        relative=(positions[i,1:3]-xy0)@rotation
        errors.append(float(np.linalg.norm(np.asarray(pose)[:2]-relative)))
    timings=read(folder/'render_timings.json',{}).get('seconds',[])
    capture=[json.loads(s)['render_wall_s'] for s in (folder/'lab3_camera/timings.jsonl').read_text().splitlines()]
    track_fail=sum(not row.get('tracking',{}).get('tracked',False) for row in decisions)
    return dict(case=case['case'],renderer=read(folder/'run_config.json')['renderer'],
        source=case['source'],target=case['target'],valid_navigation=True,
        outcome=result['outcome'],sim_seconds=result['sim_seconds'],wall_seconds=result['wall_seconds'],
        frames=result['frames'],semantic_calls=result['semantic_calls'],contacts=len(result['contacts']),
        wall_seconds_scope='Original native run() timer: includes scene and camera preparation; excludes outer Kit launcher initialization',
        strict_success=bool(scoring.get('strict_success')),practical_success=bool(scoring.get('practical_success')),
        source_completed=scoring.get('source_completed'),leg_results=result['leg_results'],
        workarea_geometry=geometry,stages_first_s=stages,tracking_failed_frames=track_fail,
        max_position_error_m=max(errors,default=None),
        render_wall_median_ms=float(np.median(capture)*1000),render_wall_p95_ms=float(np.percentile(capture,95)*1000),
        camera_transport_median_ms=float(np.median(timings)*1000) if timings else None,
        status_counts=dict(Counter(d['status'] for d in decisions)),
        timeline=[[d['observation_time_s'],d['stage'],d['status'],*d['command_vw']] for d in decisions],
        trajectory=positions[::3,[0,1,2,4,5,6]].tolist(),
        estimated_trajectory=[[d['observation_time_s'],*d.get('estimated_pose_se2',[0,0,0])] for d in decisions],
        evidence_directory=str(folder))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();plan=read(out/'experiment_plan.json');rows=[];folders=[]
    for case in plan['cases']:
        folder=out/'runs'/case['case'];rows.append(summarize(folder,case));folders.append(folder)
    for backend in ['newton_warp','ovrtx']:
        folder=out/'comparison_closed_loop'/backend/'kitchen20_03'
        if folder.exists():
            rows.append(summarize(folder,next(c for c in plan['cases'] if c['case']=='kitchen20_03')));folders.append(folder)
    scores=read(out/'v4_task_scores.json',{})
    if not scores or not read(out/'visible_target_reviews.json',{}).get('complete'):
        raise RuntimeError('Complete independent V17 task scoring and visible-RGB review before publishing')
    score_by_name={r['case']:r for r in scores.get('cases',[])}
    for row in rows:
        key=row['case'] if row['renderer']=='isaacsim_rtx' else row['case']+'_'+row['renderer']
        row['front_aligned_success']=score_by_name.get(key,{}).get('success')
        row['arrival_review']=score_by_name.get(key)
    video_jobs=[f for f,row in zip(folders,rows) if row['valid_navigation']]
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(encode,video_jobs))
    payload=dict(plan=plan,runs=rows,scene_audit=read(out/'metal_material_source_audit.json'),
        native_preflight=read(out/'preflight_final/native_preflight.json',read(out/'preflight/native_preflight.json')),
        fixed_replay=read(out/'fixed_replay/summary.json'),runtime_inventory=read(out/'runtime_inventory.json'),
        material_fidelity=read(out/'metal_fidelity_review.json'),task_scores=scores,
        execution_validation=read(out/'v4_execution_validation.json'),entry_guard_validation=read(out/'compatibility_entry_validation.json'),
        attempt_ledger=read(out/'execution_attempt_ledger.json'),
        policy_diagnosis=read(out/'policy_diagnosis.json'),
        verification=read(out/'verification.json'),integration_failures_excluded=True)
    (out/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    valid=[r for r in rows[:12] if r['valid_navigation']]
    cards=[];table=[]
    for folder,row in zip(folders,rows):
        key=row['case']+' / '+str(row['renderer'])
        if not row['valid_navigation']:
            table.append(f'<tr><td>{key}</td><td colspan="9">基础设施失败，未计导航成绩</td></tr>')
            cards.append(f'<article><h3>{key}</h3><pre>{html.escape(json.dumps(row,ensure_ascii=False,indent=2))}</pre></article>');continue
        table.append('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in [key,row['outcome'],
            row['front_aligned_success'],row['strict_success'],row['practical_success'],row['contacts'],round(row['sim_seconds'],1),
            round(row['wall_seconds'],1),row['frames'],row['semantic_calls'],round(row['render_wall_median_ms'],2)])+'</tr>')
        data=json.dumps(row,ensure_ascii=False).replace('</','<\\/')
        panels=''.join(f'<figure><img loading="lazy" src="{uri(p,"image/png")}"><figcaption>原始观测诊断 · {p.stem}</figcaption></figure>' for p in sorted(folder.glob('diagnostic_*.png')))
        cards.append(f'''<article id="{row['case']}_{row['renderer']}"><h3>{key}</h3>
        <p>{row['outcome']} · 仿真 {row['sim_seconds']:.1f} 秒 · 接触 {row['contacts']} · SAM {row['semantic_calls']} 次</p>
        <video controls preload="metadata" src="{uri(folder/'report_640x360_5fps.webm','video/webm')}"></video>
        <p class="video-status muted">当前帧状态随视频时间更新。</p>
        <canvas width="800" height="330"></canvas><p class="muted">上图为事后评价的真实轨迹；不向策略提供真实位置。视频为 640×360、5 fps，保留完整时间范围。</p>
        <details><summary>同帧 SAM、深度、近期及长期地图</summary>{panels}</details>
        <details><summary>评分、阶段、定位与耗时明细</summary><pre>{html.escape(json.dumps({k:v for k,v in row.items() if 'trajectory' not in k and k!='timeline'},ensure_ascii=False,indent=2))}</pre></details>
        <script type="application/json" class="run-data">{data}</script></article>''')
    replay_html=''
    for image_path in sorted((out/'fixed_replay').glob('*comparison*.png')):
        replay_html+=f'<figure><img src="{uri(image_path,"image/png")}"><figcaption>{image_path.stem}</figcaption></figure>'
    for video in sorted((out/'fixed_replay').glob('*.webm')):
        replay_html+=f'<p>{html.escape(video.stem)}</p><video controls preload="metadata" src="{uri(video,"video/webm")}"></video>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>深度导航 · Isaac Lab 3 / Sim 6.2 十二例与三渲染后端报告</title><style>
    :root{color-scheme:dark}body{font:16px/1.65 system-ui,sans-serif;background:#10161d;color:#e2eaf2;margin:auto;max-width:1320px;padding:24px}
    h1{font-size:32px;line-height:1.3}h2{margin-top:40px;color:#9fe3d5}article{padding:20px;background:#19232e;border-radius:12px;margin:22px 0}video{display:block;width:100%;max-width:960px;background:#000}img,canvas{max-width:100%;height:auto}canvas{background:#10161d;margin-top:16px}table{border-collapse:collapse;font-size:14px;width:100%}td,th{border-bottom:1px solid #344353;padding:9px;text-align:left}.scroll{overflow-x:auto}.muted{color:#9bafc0}pre{white-space:pre-wrap;word-break:break-word;font:12px/1.6 monospace}a{color:#99ddd2}code{overflow-wrap:anywhere;word-break:break-word}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:16px}.metrics b{font-size:28px;display:block}.metrics div{background:#19232e;padding:16px;min-width:0}nav{display:flex;gap:18px;flex-wrap:wrap}.note{border-left:4px solid #e7bb70;padding:14px;background:#24282c}details{margin:16px 0}svg{width:100%;height:auto;max-width:100%}</style>
    <h1>深度导航 · 新运行时与渲染后端实测</h1><p>Isaac Lab 3.0.0 / Isaac Sim 6.2.0.0 · rgbd-v4final（冻结 dev-v17） · scanned-kitchen20-v2</p>
    <p class="muted">本机 Sim 包版本 6.2.0.0，内置构建标识 6.2.0-rc.14+release.52805.02189a84.gl；Isaac Lab 源代码标签 v3.0.0（包元数据 28.0.0）。</p><nav><a href="#results">十二例结果</a><a href="#render">三后端对照</a><a href="#architecture">架构</a><a href="#runs">完整录像</a><a href="#evidence">核验与边界</a></nav>'''
    page+=f'<div class="metrics"><div><b>{len(valid)}/12</b>有效导航记录</div><div><b>{sum(r["front_aligned_success"] is True for r in valid)}/12</b>V17 前缘对正合同</div><div><b>{sum(r["strict_success"] for r in valid)}/12</b>原严格通过</div><div><b>{sum(r["practical_success"] for r in valid)}/12</b>原实用通过</div><div><b>{sum(r["contacts"]>0 for r in valid)}</b>出现接触的案例</div></div>'
    if not (payload['verification'] or {}).get('passed'):
        page+='<p class="note">报告预览：导航与任务评分已完成，剩余运动制动回放尚在运行。最终审计通过后将更新此页。</p>'
    page+='''<p class="note">保留原初态、地图、预算和评分。前 8 例单目标 120 仿真秒，09–12 转移任务 240 秒，包含自主到达源工作区。原 2284 项工程门按 485 份源码指纹核对复用；新版运行时兼容性另行预检。早期相机未随动的运行不计入本表。墙钟耗时包含同步推理等待，不能用仿真帧率宣称实时通过。</p>
    <h2 id="results">十二例 RTX 相机导航结果</h2><p>V17 前缘对正合同包括原始 RGB 的独立工作区范围复核、实体间距、前缘朝向与停稳确认；原严格和原实用评分保持单列。转移例必须两段均通过。未完成源工作区的 09 / 10 不能计为已经测试第二段。</p><div class="scroll"><table><thead><tr><th>案例 / 后端</th><th>终态</th><th>V17 合同</th><th>严格</th><th>实用</th><th>接触</th><th>仿真秒</th><th>墙钟秒</th><th>帧</th><th>SAM</th><th>相机中位 ms</th></tr></thead><tbody>'''+''.join(table[:12])+'''</tbody></table></div>
    <h2 id="render">case03 · 三后端闭环与同轨迹对照</h2><p>闭环运行各自产生动作和轨迹，比较的是任务行为。同轨迹重放则固定 RTX 闭环记录的相机内外参和实体姿态，在同一张卡上分别渲染；它不增加导航次数。后端渲染耗时与含文件传输的相机耗时分列，首帧编译计入冷启动。</p>'''+replay_html
    page+='<h3>各跑一次的闭环行为</h3><div class="scroll"><table><thead><tr><th>案例 / 后端</th><th>终态</th><th>V17 合同</th><th>严格</th><th>实用</th><th>接触</th><th>仿真秒</th><th>运行墙钟秒</th><th>帧</th><th>SAM</th><th>相机中位 ms</th></tr></thead><tbody>'+table[2]+''.join(table[12:])+'</tbody></table></div>'
    replay=payload['fixed_replay'] or {}
    page+='<h3>同轨迹独占相机采样耗时</h3><div class="scroll"><table><thead><tr><th>后端</th><th>GPU</th><th>相同位姿帧数</th><th>中位 ms</th><th>P95 ms</th><th>配对 RGB-D / 秒</th><th>冷启动秒</th></tr></thead><tbody>'
    for r in replay.get('runs',[]):
        page+='<tr>'+''.join(f'<td>{v}</td>' for v in [r['backend'],r['gpu'],r['frames'],round(r['median_ms'],2),round(r['p95_ms'],2),round(1000/r['median_ms'],2),round(r['cold_start']['startup_wall_s'],2)])+'</tr>'
    page+='</tbody></table></div><p class="muted">采样耗时为后端更新、GPU 同步和 RGB-D 复制到主机的墙钟时间，不含文件请求与姿态提交。RTX 每次采样包含 2 次零物理步渲染更新，另外两后端各 1 次；颜色管线采用本次记录的配置，PSNR 以 RTX 图像为参考，不代表实物画质真值。配对采样率不等于完整导航实时帧率。</p>'
    page+='<div class="scroll"><table><thead><tr><th>相对 RTX 的同位姿图像差异</th><th>平均 RGB MAE / 255</th><th>平均 PSNR dB</th><th>共同有效深度像素 MAE mm</th></tr></thead><tbody>'
    for r in replay.get('runs',[]):
        q=r['quality_against_rtx']
        if q:
            depth=[x['depth_mae_m'] for x in q if x['depth_mae_m'] is not None]
            page+='<tr>'+''.join(f'<td>{v}</td>' for v in [r['backend'],round(float(np.mean([x['mae'] for x in q])),2),round(float(np.mean([x['psnr_db'] for x in q])),2),round(float(np.mean(depth))*1000,2)])+'</tr>'
    page+='</tbody></table></div><p class="muted">深度误差仅在两后端共同有效且在 0.25–2.88 米工作范围内的像素上计算，不包含无效区域；这不是深度相机实机精度验收。</p>'
    page+='<details><summary>同轨迹对照完整统计</summary><pre>'+html.escape(json.dumps(replay,ensure_ascii=False,indent=2))+'</pre></details>'
    page+='<h3>金属材质核对</h3><p>工作台钢材使用原始 ORM 与法线贴图，黑色塑料脚垫保持独立绑定；洗手架台架 metallic=0.8、roughness=0.34。水槽盆体原资产 metallic=0，不能作为不锈钢样本。RTX 的台面纹理和高光已从原始相机图复核；三后端的金属保真差异见相同位姿原图。</p><p class="note">本场景中，Newton Warp 的钢台明显变暗，木案板与台面的外观区分、反射和贴图细节不足，不能按速度优势直接替代当前 RGB 相机。OVRTX 保留了多数物体外观与细节，但整体及钢材更暗；RTX 保留了本次核对的钢台纹理与高光。三者使用同一 USD 材质来源，原生光照能力和颜色管线不同。深度采用理想渲染输出，本轮没有实机金属表面深度退化验证。</p>'
    metal_image=out/'runs/kitchen20_02/rgb/000659.png'
    if metal_image.exists():page+=f'<figure><img src="{uri(metal_image,"image/png")}"><figcaption>原始 RTX 相机帧：不锈钢台面纹理、高光及案板工作面。此图未按视频分辨率降采样。</figcaption></figure>'
    page+='''<h2>这版策略暴露的问题</h2><p>四个以冰箱为首目标的案例 01 / 06 / 09 / 10 在约 27 秒因恢复预算耗尽而结束；日志存在目标阳性的 SAM 响应，定位仍有效，最终恢复原因是 v4_no_reachable_facing_region。不能将这些失败写成“未找到目标”或“定位丢失”。早期前缘引用被长期保留，后续测量出现 first_trusted_map_edge_locked 拒绝；它是否过早锁定了不合适的前缘，还需要独立反事实验证。</p>
    <p>case08 在目标多次检出的情况下仍在接近、到达观察位后的对正和补看之间循环，120 秒超时；最终前缘参考未验证，目标转到相机背后。控制器的恢复预算可以避免无限运行，但候选观察位、朝向与恢复策略仍存在长尾。单轮零接触、全程未失跟均不能替代任务成功或定位精度验收。</p>
    <p>本轮只测试固定静态场景初态，没有注入突发障碍或传感器故障。因此它能够定位当前卡住的可见模式，尚不能证明应对突发状况的能力。逐例观测、模块耗时和末端状态见报告末尾的策略诊断。</p>
    <p>本轮 RTX 全部观测均未触发失跟终止，但 case02 的事后最大位置偏差为 33.52 厘米。低误差的冰箱首目标案例主要在起点旋转，不能据此声称移动定位精度改善。到达目标和定位精度需分别评价。</p>
    <h2 id="architecture">当前实现与适配边界</h2>
    <svg viewBox="0 0 1120 330" role="img" aria-label="当前 RGB-D 导航与安全执行架构"><defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#87d8c7"/></marker></defs><g fill="#1e3442" stroke="#5e8a98"><rect x="10" y="50" width="230" height="95" rx="10"/><rect x="290" y="50" width="230" height="95" rx="10"/><rect x="570" y="50" width="240" height="95" rx="10"/><rect x="860" y="50" width="245" height="95" rx="10"/><rect x="290" y="215" width="230" height="90" rx="10"/><rect x="570" y="215" width="240" height="90" rx="10"/></g><g fill="#e2eaf2" font-size="18" text-anchor="middle"><text x="125" y="82">Lab 3 RGB-D 相机</text><text x="125" y="114">10 Hz / 内参外参固定</text><text x="405" y="82">RGB-D + IMU / 编码器</text><text x="405" y="114">定位与近期 / 长期地图</text><text x="690" y="82">目标 / 观察位 / SE2 规划</text><text x="690" y="114">三阶段规则策略</text><text x="982" y="82">租约与提前制动检查</text><text x="982" y="114">30 Hz 轮速 / 120 Hz PhysX</text><text x="405" y="250">SAM3.1 + BLIP2</text><text x="405" y="280">同帧语义与目标线索</text><text x="690" y="250">VLM / 学习策略：待接入</text><text x="690" y="280">候选选择与恢复建议</text></g><g stroke="#87d8c7" stroke-width="3" marker-end="url(#arrow)"><path d="M240 96H285"/><path d="M520 96H565"/><path d="M810 96H855"/><path d="M125 145V260H285" fill="none"/><path d="M405 215V150"/><path d="M690 215V150" stroke-dasharray="7 5"/></g></svg>
    <p>原始 RGB 与深度经相机标定进入 RGB-D 定位、原生 IMU / 编码器融合和全高度射线柱体二维地图；SAM3.1 在当前 RGB 上提供语义掩码。目标身份、工作区前缘和观察位由实测 RGB-D 建立，再交给原三阶段策略、SE2 路径规划、安全租约和提前制动检查。同步控制器以 30 Hz 输出轮速，PhysX 以 120 Hz 执行，相机观测为 10 Hz。当前仍是冻结的规则与几何策略，本轮未训练或接入 VLM。</p>
    <div class="scroll"><table><thead><tr><th>层</th><th>当前实现与职责</th><th>边界</th></tr></thead><tbody>
    <tr><td>传感器</td><td>RGB 1280×720；Z 深度 512×512；原相机安装偏置、不同视场与米制深度。IMU 和关节编码器在 120 Hz 物理步采样。</td><td>深度无效像素保留为未知，RGB / Depth 不假定像素天然对齐。</td></tr>
    <tr><td>定位与地图</td><td>rgbd_v4 原生融合、RGB-D 配准及图优化；dual_map.py 保留近期与长期的射线空间证据。</td><td>时间衰减不产生自由空间；当前深度障碍仍可否决旧路线。</td></tr>
    <tr><td>语义与目标</td><td>独立 GPU7 服务读取当前 RGB、类别、序号和时间；目标身份、前缘及有限工作区由 RGB-D 测量建立。</td><td>同帧请求与归档 RGB 做哈希比对；语义服务不接收场景几何或真实位置。</td></tr>
    <tr><td>决策与路径</td><td>operable.py / policy.py 实现环视、目标接近、前缘进场；观察位和 SE2 路线经过原几何检查。</td><td>卡住时进入有界补看、重规划或恢复，超过原预算按原终态退出。</td></tr>
    <tr><td>控制与安全</td><td>receiver.py 在仿真拥有者同一 PID 中运行，检查时效租约、机体扫掠与全部提前制动分支后写入轮速。</td><td>相机和语义推理暂停仿真时间；30 Hz 是仿真控制频率，不是已验收的墙钟实时频率。</td></tr>
    <tr><td>新运行时适配</td><td>entry.py 保留原策略与 PhysX 执行；renderer_service.py 用 Lab 3 Camera 提供三后端图像。后八例使用每卡一个 RTX 服务，多案例提交独立相机与实体姿态。</td><td>每例物理、策略、地图和任务状态独立。位姿仅用于模拟相机成像与事后评价。</td></tr>
    </tbody></table></div>
    <p>新兼容层通过 Isaac Lab 3 启动 Sim 6.2，并把相机渲染隔离为 Lab 3 相机服务。三种后端都消费同一份相机位姿和实体姿态；这些模拟器内部量仅用于生成传感器图像和事后评价，不提供给策略。导航物理始终由同一 Sim 6.2 PhysX 负责，避免把渲染差异和物理引擎差异混合。相机请求期间导航仿真时钟暂停。Newton 的模型只承担渲染场景表示，不推进导航物理。<a href="https://docs.nvidia.com/isaaclab/3.0/concepts/renderers">Isaac Lab 3 渲染后端文档</a></p>
    <p>金属检查包括材质绑定到具体网格子集、ORM 的颜色空间和通道连接、法线贴图及 MDL / PreviewSurface 网络。原始图层参数与文件指纹保持；不通过改色替代不锈钢。Newton Warp 的材质与光照能力若不能重现原金属反射，会在对照中记录为保真限制。</p>
    <p>新版显式入口为 <code>depth_method/scripts/run_v4final_sim62.py</code>，在启动前核对冻结 485 份来源、匹配的完整 2284 项工程门、原初态及预算；已有执行记录的输出目录拒绝覆盖。准备好的任务需配置已启动的相机与语义服务，容器内使用 <code>source /home/ubuntu/isaaclab3-sim62.env</code> 后，以该环境的 Python 调用入口及 <code>--output &lt;新的任务目录&gt; --device cpu</code>。冻结策略发布选择保持 rgbd-v4final。</p>
    <h3>VLM / 神经网络决策层的可行接入（尚未实现）</h3><p>将 RGB、深度和累计二维地图输入学习策略是可行方向，但需要把时间、相机标定、地图坐标系、当前定位和短期动作历史一同定义清楚。建议先让轻量 VLM 在较低频率选择观察位、目标、重规划或恢复动作，再由现有几何规划与制动检查执行。深度保留米制数值与有效像素标记；地图同时给出自由、占据、未知和证据年龄，避免模型把未知区域当可通行区域。具体更新频率须经目标硬件实测确定。</p>
    <p>输出应为受限结构，例如目标编号、地图中的候选位编号、观察方向和停止 / 重规划请求；过期或越界提案由执行层拒绝。这样能够学习应对状态机长尾，同时保留确定的运动边界。普通 VLM 直接输出长距离轨迹或轮速，需要额外训练和闭环验证，不能仅靠提示词保证碰撞安全。SayCan 提供了语言任务选择结合可执行性评分的研究实例；RT-2 则展示了以机器人轨迹训练视觉语言动作模型的另一条路线。两者不构成本项目的性能保证。<a href="https://say-can.github.io/">SayCan 原论文项目页</a> · <a href="https://robotics-transformer2.github.io/">RT-2 原论文项目页</a></p>
    <p>若追求更低推理开销，可训练图像 / 地图编码器与带短期记忆的网络，先模仿高层候选选择和恢复决策。成功轨迹、失败前的观测、被安全检查拒绝的动作及人工纠正都可作为训练材料。本次十二例应继续保留为评测条件，不能一边用它们调策略，一边把同条件成绩当作泛化结论；当前样本量也不足以证明学到的策略稳定。VLM 无法替代正确的深度、材质、标定和定位前端。</p>
    <h2 id="runs">各例完整闭环录像</h2>'''+''.join(cards)
    page+='''<h2 id="evidence">核验、历史失败与适用范围</h2><p>所有素材已直接嵌入本 HTML，可离线查看。原始 RGB-D、逐帧决策、运动传感器、物理状态和回执在同目录保留。冻结源码与原工程门通过不替代新版传感器、完整导航、定位精度、实时、硬件或机械臂验收。</p>'''
    page+='<p>兼容阶段保留了三条无效闭环记录：旧相机未随动一条，以及实体姿态版本未发布的三后端准备轮两条；共 903 帧、183 次 SAM，不计本轮正式导航成绩。另有 8 例渲染器初始化超时，导航和 SAM 均为 0，改用共享相机服务后才正式执行。旧结果和失败回执全部保留。</p>'
    for title,key in [('新版原生预检','native_preflight'),('运行时实际版本','runtime_inventory'),('新版入口准入核验','entry_guard_validation'),('材质与图层源核对','scene_audit'),('金属与非金属源定义','material_fidelity'),('V17 独立任务评分','task_scores'),('实际控制合同核验','execution_validation'),('逐例策略诊断与模块耗时','policy_diagnosis'),('独立来源与提前制动回放','verification'),('执行尝试与排除记录','attempt_ledger')]:
        page+=f'<details><summary>{title}</summary><pre>{html.escape(json.dumps(payload[key],ensure_ascii=False,indent=2))}</pre></details>'
    page+='''<script>for(const article of document.querySelectorAll('article')){const el=article.querySelector('.run-data');if(!el)continue;const d=JSON.parse(el.textContent),c=article.querySelector('canvas'),g=c.getContext('2d'),a=d.trajectory;if(!a?.length)continue;g.fillStyle='#9bafc0';g.fillText('真实轨迹（事后评价） / 红点：当前视频时刻',18,24);const xs=a.map(r=>r[1]),ys=a.map(r=>r[2]),x0=Math.min(...xs)-.3,y0=Math.min(...ys)-.3,s=Math.min(730/(Math.max(...xs)-x0+.3),260/(Math.max(...ys)-y0+.3));function draw(t){g.clearRect(0,35,800,295);g.strokeStyle='#66d6bc';g.lineWidth=2;g.beginPath();a.forEach((r,i)=>{const x=30+(r[1]-x0)*s,y=305-(r[2]-y0)*s;i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke();const r=a.reduce((p,r)=>Math.abs(r[0]-t)<Math.abs(p[0]-t)?r:p);g.fillStyle='#ff9d75';g.beginPath();g.arc(30+(r[1]-x0)*s,305-(r[2]-y0)*s,5,0,7);g.fill()}function update(t){draw(t);if(d.timeline?.length){const r=d.timeline.reduce((p,r)=>Math.abs(r[0]-t)<Math.abs(p[0]-t)?r:p);article.querySelector('.video-status').textContent=`仿真 ${r[0].toFixed(1)} s · 阶段 ${r[1]} · ${r[2]} · v=${r[3].toFixed(3)} m/s, w=${r[4].toFixed(3)} rad/s`}}update(0);article.querySelector('video').addEventListener('timeupdate',e=>update(e.target.currentTime))}</script></html>'''
    (out/'index.html').write_text(page)
    print(json.dumps(dict(report=str(out/'index.html'),valid_runs=len(valid),embedded_videos=len(video_jobs)+len(list((out/'fixed_replay').glob('*.webm'))),bytes=len(page.encode()))))


if __name__=='__main__':main()
