"""Build a self-contained, measured lit-scene comparison report."""
import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for block in iter(lambda:s.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();root=out.parents[1]
    data=json.loads((out/'results.json').read_text());trials=data['trials'];protocol=data['protocol']
    audit=json.loads((out/'asset_audit.json').read_text())
    light_ev=float(protocol.get('light_exposure_offset_ev',0.))
    effective_aa=sorted({r['result']['effective_antialiasing_setting'] for r in trials})
    assert len(effective_aa)==1, effective_aa
    effective_renderers=sorted({r['result']['renderer'] for r in trials})
    assert len(effective_renderers)==1,effective_renderers
    effective_renderer=effective_renderers[0]
    assert len(trials)==6 and all(r['returncode']==0 and r['result']['passed'] for r in trials)
    assert [r['variant'] for r in trials]==protocol['order']
    inputs=json.loads((out/'input_manifest.json').read_text())
    for path,row in inputs.items():
        if sha(root/path)!=row['sha256']:raise ValueError('Input export changed during comparison: '+path)
    result={};representatives={};details=audit['variants']
    for variant in ('high_detail','isaac_sim'):
        rows=[r for r in trials if r['variant']==variant];assert len(rows)==3
        representative=out/f'trial_{rows[0]["trial"]:02d}_{variant}';representatives[variant]=representative
        med=lambda f:float(statistics.median(f(r) for r in rows))
        memory=[];utilization=[]
        for r in rows:
            directory=out/f'trial_{r["trial"]:02d}_{variant}'
            for sample in csv.reader((directory/'gpu_samples.csv').read_text().splitlines()):
                if len(sample)>=5:
                    try:memory.append(float(sample[2].split()[0]));utilization.append(float(sample[3].split()[0]))
                    except ValueError:pass
        result[variant]=dict(meshes=details[variant]['mesh_count'],points=details[variant]['points'],
            polygons=details[variant]['polygons'],triangles=details[variant]['triangles'],
            usdz_bytes=inputs[f'exports/{variant}/'+('classroom_full_detail_with_lights.usdz' if variant=='high_detail' else 'classroom_robot_sim.usdz')]['bytes'],
            stage_open_s=med(lambda r:r['result']['stage_open_s']),
            physics_mean_ms=med(lambda r:r['result']['physics']['mean_ms']),
            physics_p95_ms=med(lambda r:r['result']['physics']['p95_ms']),
            physics_rtf=med(lambda r:r['result']['physics_rtf']),
            rgbd_mean_ms=med(lambda r:r['result']['rgbd']['mean_ms']),
            rgbd_p95_ms=med(lambda r:r['result']['rgbd']['p95_ms']),
            rgbd_fps=med(lambda r:r['result']['rgbd']['throughput_hz']),
            rgbd_trial_mean_range_ms=[min(r['result']['rgbd']['mean_ms'] for r in rows),max(r['result']['rgbd']['mean_ms'] for r in rows)],
            render_32_frame_warmup_s=med(lambda r:r['result']['render_warm_s']),
            gpu_device_peak_mib=max(memory) if memory else None,
            measured_frame_min_valid_depth=min(q['valid_depth_fraction'] for r in rows for q in r['result']['quality']),
            requested_physics_steps=sum(r['result']['physics_requested_steps'] for r in rows),
            observed_physics_steps=sum(r['result']['physics_observed_steps'] for r in rows))
    comparisons={}
    for key in ('usdz_bytes','points','polygons','triangles','stage_open_s','physics_mean_ms','rgbd_mean_ms','gpu_device_peak_mib'):
        comparisons[key]=dict(high_detail_over_isaac=result['high_detail'][key]/result['isaac_sim'][key],
            isaac_reduction_percent=(1-result['isaac_sim'][key]/result['high_detail'][key])*100)
    depth_pairs=[]
    for view in range(4):
        x=np.load(representatives['high_detail']/f'view_{view}_depth.npy')
        y=np.load(representatives['isaac_sim']/f'view_{view}_depth.npy')
        valid=np.isfinite(x)&np.isfinite(y)&(x>.05)&(y>.05)&(x<50)&(y<50)
        diff=np.zeros_like(x);np.subtract(x,y,out=diff,where=valid);np.abs(diff,out=diff);values=diff[valid]
        assert values.size>0
        depth_pairs.append(dict(view=view,common_valid_pixels=int(valid.sum()),
            median_mm=float(np.median(values)*1000),p95_mm=float(np.percentile(values,95)*1000),
            p99_mm=float(np.percentile(values,99)*1000),max_mm=float(values.max()*1000),
            greater_than_20mm_percent=float((values>.02).mean()*100)))
        t=np.clip(diff/.05,0,1);t[~valid]=0
        color=np.stack((255*t,80*(1-t),220*(1-t)),axis=-1).astype(np.uint8);color[~valid]=[95,95,95]
        Image.fromarray(color).save(out/f'depth_difference_{view}.png')
    assert all(r['result']['light_exposure_ev']==[light_ev]*17 for r in trials)
    summary=dict(scope='Two non-mobile exports, all17original lights on with common exposure override; measured components, not navigation throughput',
        completed_trials=6,prior_incomplete_attempts_retained=[f'../classroom_export_comparison_20261108_v{i}' for i in range(1,5)],
        light_exposure_offset_ev=light_ev,light_power_multiplier=2**light_ev,
        antialiasing_requested=protocol['anti_aliasing'],antialiasing_observed=effective_aa[0],
        renderer_requested=protocol['renderer'],renderer_observed=effective_renderer,
        metrics=result,comparison=comparisons,depth_difference=depth_pairs,
        canonical_lights_match=audit['identical_original_lights'],retained_meshes_verified=len(audit['shared_geometry_verified']),
        source_axis={k:v['up_axis'] for k,v in details.items()},
        correction_x_deg={k:v['axis_correction_x_deg'] for k,v in details.items()},
        input_exports_unchanged=True,model_inference_calls=0,navigation_executions=0,
        frozen_navigation_default_changed=False,protocol=protocol)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    def image(path):return 'data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()
    images={}
    for variant,directory in representatives.items():
        images[variant]={mode:[image(directory/f'view_{i}_{mode}.png') for i in range(4)] for mode in ('rgb','depth')}
    differences=[image(out/f'depth_difference_{i}.png') for i in range(4)]
    names={'high_detail':'高细节版 high_detail','isaac_sim':'仿真版 isaac_sim'}
    def fmt(v,d=2):return f'{v:,.{d}f}'
    table_rows=[]
    for label,key,unit,digits in [
        ('USDZ大小','usdz_bytes','MiB',2),('网格数','meshes','',0),('顶点数','points','',0),
        ('多边形数','polygons','',0),('三角化面数','triangles','',0),
        ('场景打开耗时','stage_open_s','s',3),('物理单步平均','physics_mean_ms','ms',3),
        ('物理单步P95','physics_p95_ms','ms',3),('纯物理RTF','physics_rtf','倍',2),
        ('开灯双相机取帧平均','rgbd_mean_ms','ms',2),('开灯双相机取帧P95','rgbd_p95_ms','ms',2),
        ('开灯双相机取帧速度','rgbd_fps','帧/s',2),('GPU整卡峰值显存','gpu_device_peak_mib','MiB',0),
    ]:
        values=[result[k][key]/(1024**2 if key=='usdz_bytes' else 1) for k in names]
        table_rows.append('<tr><th>'+label+'</th>'+''.join('<td>'+fmt(v,digits)+' '+unit+'</td>' for v in values)+'</tr>')
    trial_rows=[]
    for r in trials:
        x=r['result']
        trial_rows.append(f'<tr><td>{r["trial"]}</td><td>{html.escape(r["variant"])}</td><td>{r["app_ready_s"]:.2f}</td>'
            f'<td>{x["stage_open_s"]:.3f}</td><td>{x["physics"]["mean_ms"]:.3f}</td>'
            f'<td>{x["rgbd"]["mean_ms"]:.2f}</td><td>{x["rgbd"]["p95_ms"]:.2f}</td></tr>')
    s=result['high_detail'];t=result['isaac_sim'];ratio=comparisons['rgbd_mean_ms']['high_detail_over_isaac']
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实教室两种非mobile导出：开灯仿真性能比较</title><style>
body{{margin:0;background:#f2f5f8;color:#203146;font:16px/1.75 system-ui;overflow-wrap:anywhere}}main{{max-width:1150px;margin:auto;padding:28px 18px}}
section{{background:white;border:1px solid #dce5ed;border-radius:12px;padding:22px;margin:18px 0}}h1{{line-height:1.4;font-size:30px}}
h2{{font-size:22px}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #dce5ed}}
thead{{background:#edf3f8}}.scroll{{overflow:auto}}.pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}figure{{margin:0;min-width:0}}img{{width:100%;display:block;background:#151a22}}
.note{{background:#fff1dc;border-left:5px solid #c27a19;padding:16px}}button,select{{font:inherit;margin:5px;padding:6px 12px}}
a{{color:#1262a9}}code{{overflow-wrap:anywhere}}.muted{{color:#53677b;font-size:14px}}@media(max-width:650px){{.pair{{grid-template-columns:minmax(0,1fr)}}main{{padding:16px 10px}}section{{padding:14px}}h1{{font-size:25px}}}}
</style><main><p class="muted">2026-11-08 · 真实导出资产的新组件实测 · 排除mobile</p><h1>教室高细节版与Isaac仿真版：17盏灯开启下的速度差异</h1>
<section><h2>实测结论</h2><p>相同GPU4（RTX4090）、相同17盏原灯、相同相机和主要碰撞体下，仿真版双相机取帧为<strong>{t['rgbd_mean_ms']:.2f}毫秒/帧（{t['rgbd_fps']:.2f}帧/秒）</strong>，高细节版为<strong>{s['rgbd_mean_ms']:.2f}毫秒/帧（{s['rgbd_fps']:.2f}帧/秒）</strong>；高细节版耗时是仿真版的<strong>{ratio:.2f}倍</strong>。数值取各场景三次独立进程的试次均值之中位数。</p>
<p>USDZ大小减少{comparisons['usdz_bytes']['isaac_reduction_percent']:.2f}%，多边形减少{comparisons['polygons']['isaac_reduction_percent']:.2f}%。这些比例不能直接当作仿真加速倍数。</p>
<p><strong>本轮没有观察到仿真版明显的帧率优势。</strong>高细节版三次取帧均值范围为{s['rgbd_trial_mean_range_ms'][0]:.2f}～{s['rgbd_trial_mean_range_ms'][1]:.2f}毫秒，仿真版为{t['rgbd_trial_mean_range_ms'][0]:.2f}～{t['rgbd_trial_mean_range_ms'][1]:.2f}毫秒，存在重叠；中位差约{abs(100*(t['rgbd_mean_ms']/s['rgbd_mean_ms']-1)):.1f}%，不能据此宣称稳定加速。固定的灯光、材质、像素量、双渲染产品、读回和引擎调度仍然存在，尚未逐项剖析各自占比。</p>
<p>17盏原灯均开启；由于原导出参数在此实时配置下画面偏暗，本轮在两份独立包装层对原灯统一增加<strong>+{light_ev:.0f}EV曝光（发光倍率{2**light_ev:.0f}倍）</strong>。位置、方向、尺寸、颜色和原始强度基值相同，没有额外补光灯，没有修改原始文件，也未做实物照度标定。</p>
<p class="note">这是场景加载、8动态方块的CPU物理与开灯RGB-D采集组件测试。没有运行导航策略、SAM3、SLAM或实际机器人；纯物理RTF不等于完整导航RTF。渲染时物理暂停，全部图像确实由开启的原灯照明。</p></section>
<section><h2>坐标与公平比较</h2><p>高细节资产<strong>Y向上</strong>，仿真资产<strong>Z向上</strong>，两者均为米。高细节版在独立包装层绕X轴旋转+90°，再使用同一地板归零平移；没有修改原始导出。未经转换直接接入Z向上仿真会把地板立起来。</p>
<p>规范坐标中17盏灯的输入参数及空间姿态一致，21份保留网格的顶点/拓扑哈希和规范位姿一致。两场景统一使用10个主要静态三角网格碰撞体，均不为微小气泡创建碰撞体；相同8个动态方块与120Hz步长。高细节版实际是22个网格，仿真版21个，主要差异是一个合并的高密度气泡网格，而非5.8万个独立USD对象。</p>
<p>绝对尺度来自扫描拟合，导出记录没有独立实物尺基线；本次没有把它当作新的实机标定。</p></section>
<section><h2>指标比较</h2><div class="scroll"><table><thead><tr><th>指标</th><th>高细节版</th><th>Isaac仿真版</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<p class="muted">前三类时序数据分别计时；不相加冒充端到端。GPU显存为整卡观测峰值，包含驱动及应用；非模型张量占用。缓存未清空，场景打开不是冷存储基准。</p></section>
<section><h2>开灯画面与深度审查</h2><p>四个相同的室内视点，RGB1280×720与深度512×512，2个RTX子帧。以下图像均来自实际渲染缓冲区；HTML包含全部图片，可离线查看。</p>
<label>视点 <select id="view"><option value="0">视点1</option><option value="1">视点2</option><option value="2">视点3</option><option value="3">视点4</option></select></label>
<label>画面 <select id="mode"><option value="rgb">RGB（原灯开启）</option><option value="depth">深度（0～10米）</option></select></label>
<div class="pair"><figure><figcaption>高细节版</figcaption><img id="high_detail" src="{images['high_detail']['rgb'][0]}"></figure>
<figure><figcaption>Isaac仿真版</figcaption><img id="isaac_sim" src="{images['isaac_sim']['rgb'][0]}"></figure></div>
<p id="depthstats"></p><details><summary>查看两者深度差异图</summary><p>蓝到红代表绝对深度差0～5厘米，灰色表示任一方深度无效；差异不用于导航。</p><img id="difference" src="{differences[0]}"></details>
<p>法线贴图改变外观，但不会恢复气泡的真实几何起伏。主要碰撞结构相同不表示两份深度图逐像素相同；近景传感器真实性还需单独核验。</p></section>
<section><h2>六次测量与方法</h2><p>顺序为高→仿真→仿真→高→高→仿真。单独预检进程不参与计时；每次测量新启动独立进程，120步物理预热后测1200步，四视点32帧渲染预热后测80帧。已核验7200个请求物理步与回调逐项一致，6次共480个计时RGB-D帧。图像保存、PNG编码与结果归档均在取帧计时外。</p>
<div class="scroll"><table><thead><tr><th>试次</th><th>场景</th><th>应用启动s</th><th>场景打开s</th><th>物理均值ms</th><th>RGB-D均值ms</th><th>RGB-D P95ms</th></tr></thead><tbody>{''.join(trial_rows)}</tbody></table></div>
<p>使用最小SimulationApp/isaacsim.exp.base.python.kit与单GPU。最初请求RayTracedLighting/AA=0，但渲染产品初始化覆盖了全局配置；六次实际生效均为<strong>{effective_renderer} + AA={effective_aa[0]}（DLSS）</strong>。本报告按实际设置解释，不能作为RayTracedLighting或无AA测试结果。输出缓冲区分辨率逐帧核验。其他GPU及共享主机有并行任务，未做整机独占或清空OS/NFS/着色器缓存，三次结果是此环境的有限组件证据。</p>
<p>完整GUI入口首次在尚未加载资产时未到达app-ready，约314秒后只停止本任务进程；第二次独立预检拒绝了未统一的Y/Z坐标。旧原亮度组完成5/6个调度记录后，第6轮的进度JSON读取竞态中断调度；旧增亮组第1轮也有同样中断。各原始结果与中断保留，不补写旧组完成状态。当前使用原子状态发布和容错读取重新执行整组六次，未择优替换某一旧性能数字。</p>
<p><a href="../classroom_export_comparison_20261108_v1/startup_interruption.json">GUI准备记录</a> · <a href="../classroom_export_comparison_20261108_v2/preflight/failure.json">坐标预检记录</a> · <a href="../classroom_export_comparison_20261108_v3/driver_interruption.json">原亮度中断记录</a> · <a href="../classroom_export_comparison_20261108_v4/driver_interruption.json">旧增亮组中断记录</a> · <a href="harness_checks.json">状态发布并发核验</a></p></section>
<section><h2>接入建议</h2><p>日常物理仿真和导航调试优先使用Isaac版，收益主要是存储、资源管理和本轮约{comparisons['gpu_device_peak_mib']['isaac_reduction_percent']:.1f}%的整卡峰值显存减少；本轮不能宣称渲染明显变快。高细节版用于近景材质、气泡起伏与渲染对照。需要更快时，下一步应分别测相机分辨率、子帧数、17盏区域灯及透明材质的开销，不能把本次资产对照当成这些项目已优化。</p>
<p>另提供两个<strong>干净的开灯场景层</strong>：<a href="high_detail_lit.usda">高细节版（已转Z向上）</a>、<a href="isaac_sim_lit.usda">Isaac仿真版</a>。已移除测试用8个方块和相机，保留17灯、共同曝光和10个主要静态碰撞体；<a href="lit_scene_readiness.json">USD核验</a>通过，尚未接机器人进行导航验收。下面的matched场景仅供复现性能试验，包含测试探针。</p>
<p>没有更换当前rgbd-v2final或雷达v8final，没有启动新的导航评测。</p>
<p><a href="summary.json">指标总结</a> · <a href="results.json">六次完整原始数据</a> · <a href="asset_audit.json">网格与灯光审计</a> · <a href="protocol.json">固定测试协议</a> · <a href="input_manifest.json">原始输入哈希</a> · <a href="high_detail_matched.usda">高细节规范场景</a> · <a href="isaac_sim_matched.usda">Isaac规范场景</a></p></section></main>
<script>const images={json.dumps(images)},differences={json.dumps(differences)},stats={json.dumps(depth_pairs)};
function refresh(){{const v=+document.querySelector('#view').value,m=document.querySelector('#mode').value;
for(const k of ['high_detail','isaac_sim'])document.getElementById(k).src=images[k][m][v];
document.querySelector('#difference').src=differences[v];const s=stats[v];document.querySelector('#depthstats').textContent=`同视点有效深度比较：中位差${{s.median_mm.toFixed(3)}}毫米，P95差${{s.p95_mm.toFixed(3)}}毫米，超过2厘米的像素占${{s.greater_than_20mm_percent.toFixed(2)}}%。`;}}
document.querySelector('#view').onchange=refresh;document.querySelector('#mode').onchange=refresh;refresh();</script></html>'''
    (out/'index.html').write_text(body)
    receipt=dict(passed=True,valid_trials=6,measured_rgbd_frames=480,
        physics_steps_requested=sum(r['requested_physics_steps'] for r in result.values()),
        physics_steps_observed=sum(r['observed_physics_steps'] for r in result.values()),
        inputs_verified_unchanged=len(inputs),source_sha256={p.name:sha(p) for p in (out/'source').glob('*.py')},
        report_builder_sha256=sha(Path(__file__)),summary_sha256=sha(out/'summary.json'),
        report_sha256=sha(out/'index.html'),navigation_runs=0,semantic_model_calls=0)
    (out/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(metrics=result,comparison=comparisons,depth_difference=depth_pairs),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
