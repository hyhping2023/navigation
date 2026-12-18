"""Standalone local-experiment evidence; no navigation-success substitution."""
import base64
import hashlib
import html
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def data(path,mime='image/png'):return f'data:{mime};base64,'+base64.b64encode(path.read_bytes()).decode()
def esc(v):return html.escape(str(v))

def figures(exp,perception,static):
    fig,axes=plt.subplots(2,1,figsize=(12,4),sharex=True)
    for ax,name in zip(axes,('faucet','basin')):
        records=perception['observations'][name];x=[r['time_s'] for r in records]
        ax.scatter(x,[1 if r['detections'] else 0 for r in records],
            c=['#17b8aa' if r['detections'] else '#d66860' for r in records],s=20)
        for r in records:
            if r['committed']:ax.axvline(r['time_s'],color='#ae58da',alpha=.8)
        ax.axvspan(97.8,99.7,color='gold',alpha=.2)
        ax.set_yticks([0,1],['no detection','detected']);ax.set_title(name+' | purple = stopped pair commit')
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Original v27 simulation time (s); old later poses are NOT new-policy outcomes')
    fig.tight_layout();fig.savefig(OUT/'perception_timeline.png',dpi=130);plt.close(fig)
    plan=read(OUT/'static_view_plan.json');selected=plan['selected'];seq=selected['map_sequence']
    with np.load(CASE/'maps'/f'{seq:06d}.npz') as z:
        origin=z['origin'];res=float(z['resolution']);free=z['single_free'];occ=z['single_occupied']
        colors=np.full((*free.shape,3),.43);colors[free]=[.12,.28,.24];colors[occ]=[.8,.32,.25]
    fig,ax=plt.subplots(figsize=(8,6));extent=[origin[0],origin[0]+free.shape[0]*res,origin[1],origin[1]+free.shape[1]*res]
    ax.imshow(colors.transpose(1,0,2),origin='lower',extent=extent)
    c=np.array(selected['center']);q=np.array(selected['point']);p=np.array(selected['original_pose'])
    ax.add_patch(plt.Circle(c[:2],1.5,fill=False,color='cyan',ls='--',label='1.5 m observation radius'))
    ax.scatter(*c[:2],marker='*',s=150,color='cyan',label='basin RGB-D reference')
    ax.scatter(*p[:2],s=100,color='yellow',label='original robot / selected observer')
    if selected['path'] is not None:
        path=np.array(selected['path']);ax.plot(*path.T,color='yellow',label='candidate route NOT executed')
    ax.arrow(*q,.4*(c[0]-q[0]),.4*(c[1]-q[1]),width=.01,color='yellow',length_includes_head=True)
    ax.set_xlim(min(p[0],c[0])-1.3,max(p[0],c[0])+1.3);ax.set_ylim(min(p[1],c[1])-1.6,max(p[1],c[1])+1.6)
    ax.set_aspect('equal');ax.set_xlabel('estimated map x (m)');ax.set_ylabel('estimated map y (m)')
    ax.set_title(f'Original causal map {seq/10:.1f}s | basin distance {selected["radius_m"]:.3f}m')
    ax.legend(loc='lower left',fontsize=8);fig.tight_layout();fig.savefig(OUT/'observation_map.png',dpi=130);plt.close(fig)
    results=static['records'];fig,axes=plt.subplots(1,len(results),figsize=(7*len(results),4),squeeze=False)
    for ax,r in zip(axes.flat,results):
        ax.imshow(Image.open(OUT/'static_rtx'/(r['stem']+'.png')))
        with np.load(OUT/'static_rtx'/(r['stem']+'.masks.npz')) as z:
            for i,mask in enumerate(z['masks']):
                ax.contour(mask,levels=[.5],colors=['cyan' if i%2==0 else 'magenta'],linewidths=.8)
        ax.set_title(f'{r["label"]}: {r["targets"]} detection(s)\nscores={r["scores"]} depth={r["valid_mask_depth_returns"]}')
        ax.axis('off')
    fig.suptitle('NEW static RTX views at assumed observation poses | no route execution',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'static_observation_views.png',dpi=130);plt.close(fig)

def main():
    exp=read(OUT/'local_experiment.json');per=read(OUT/'perception_replay.json')
    static=read(OUT/'static_perception_validation.json');media=read(OUT/'media_validation.json')
    depth_review=read(OUT/'static_depth_review.json');materials=read(OUT/'metal_material_source_audit.json')
    old_materials=read(CASE.parents[1]/'metal_material_source_audit.json')
    material_equal=all(materials[k]==old_materials[k] for k in ('metal_worktable_bindings','original_material_shader_values'))
    assert materials['passed'] and material_equal
    assert exp['completed'] and static['completed'] and media['passed']
    # Cross-check independently computed semantic entry replays exactly.
    semantic_equal=exp['observations']==per['observations']
    assert semantic_equal
    suites=ET.parse(OUT/'local_tests.xml').getroot();cases=list(suites.iter('testcase'))
    assert len(cases)==16 and all(len(c)==0 for c in cases)
    figures(exp,per,static)
    probes=exp['probes'];rows=[]
    for p in probes:
        center=p.get('center',p.get('target'))
        if p['mode']=='front_free':
            command=p['command'];status=p['reason'];visual=p['visual']
            detail=f"局部视觉候选 {np.round(visual['proposed'],4).tolist()}，原生认证 {visual['native_certified']}；{visual['reason']}"
        else:command=None;status='仅停靠候选枚举';detail='保持原v27前缘作为受控对照，未重新拟合盆体前缘'
        rows.append(f'<tr><td>{p["time_s"]:.1f}</td><td>{esc(p["target_name"])}</td><td>{esc(p["mode"])}</td>'
            f'<td>{p["source_sequence"]}</td><td>{"有" if p["selected"] else "无"}</td><td>{esc(command)}</td><td>{esc(status)}<br>{esc(detail)}</td></tr>')
    basin_free=[p for p in probes if p['mode']=='front_free' and p['target_name']=='basin']
    good=[p for p in basin_free if p['reason']=='native_certified']
    forward=[p for p in good if p['command'][0]>0]
    visual_forward=[p for p in basin_free if p['visual']['native_certified'] and p['visual']['proposed'][0]>0]
    localization_wait=[p for p in basin_free if p['reason']=='translation_localization_wait']
    old_basin=[p for p in probes if p['mode']=='old_front_fixed' and p['target_name']=='basin']
    paired_ids={p['sequence'] for p in old_basin}
    static_good=sum(r['targets']>0 and any(n>=20 for n in r['valid_mask_depth_returns']) for r in static['records'])
    reference=per['summary'];near=[r for r in per['observations']['basin'] if 97.8<=r['time_s']<=99.7]
    conclusion=dict(experiment_completed=True,scope='local components plus static views, not a navigation run',
        new_navigation_runs=0,new_offline_model_calls=77+static['model_calls'],
        original_baseline_navigation_runs_reused=1,
        original_views_basin_detected=reference['basin']['detections'],original_views=77,
        first_near_checkpoint_basin_commits=sum(r['committed'] for r in near),
        basin_front_free_reachable=sum(p['selected'] for p in basin_free),basin_probe_states=len(basin_free),
        basin_native_certified_actions=len(good),basin_native_certified_forward_actions=len(forward),
        basin_native_certified_visual_forward_actions=len(visual_forward),
        paired_old_front_routes=sum(p['selected'] for p in old_basin),paired_states=len(paired_ids),
        paired_front_free_routes=sum(p['selected'] for p in basin_free if p['sequence'] in paired_ids),
        old_logged_translation_localization_waits=len(localization_wait),
        static_views_with_metric_detection=static_good,static_views=len(static['records']),
        local_behavior_checks=f'{len(cases)}/{len(cases)}',causal_maps_identical=exp['same_maps_passed'],
        semantic_entry_independent_replays_identical=semantic_equal,
        full_navigation_success_evaluated=False,default_or_frozen_candidate_modified=False,
        materials_equal_to_v27=material_equal,static_depth_review=depth_review['records'],
        clipping_tests='Synthetic servo/provenance checks only; full cropped-mask association path not validated',
        prototype='Not a production policy: probe_travel / probe_visual bypass full runtime scheduling; inherited full step_native remains v27')
    write(OUT/'summary.json',conclusion)
    table=''.join(rows)
    static_text='；'.join(f'{esc(r["label"])}：{r["targets"]}个检测、深度支持{esc(r["valid_mask_depth_returns"])}' for r in static['records'])
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>盆体与无前缘控制：局部实验</title><style>
body{{margin:0;background:#101722;color:#e9eff6;font:16px/1.75 system-ui,sans-serif}}main{{max-width:1100px;margin:auto;padding:24px}}
h1{{font-size:27px}}h2{{font-size:21px;margin-top:32px}}p{{max-width:1000px}}img,video{{max-width:100%;height:auto;border-radius:10px}}
.card{{background:#1c2939;padding:18px;border-radius:12px;margin:16px 0}}.note{{border-left:4px solid #f8c86a;padding-left:16px}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:13px;min-width:870px;width:100%}}td,th{{border:1px solid #475569;padding:8px;vertical-align:top}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}a{{color:#70ddd2}}summary{{cursor:pointer}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
</style><main>
<h1>盆体定位、径向观察位、移除前缘：局部实验</h1>
<p><b>当前组合尚未通过局部感知验证：</b>新观察位2张静态图均未检出盆体。去前缘后的路线与动作可行性单独列在下表，不能用它代替实际停靠成功。</p>
<p class="note"><b>本轮没有执行新的闭环导航。</b>实验包括77张历史RGB重新推理、原停稳窗口定位回放、完整原因果地图上的独立指令检查，以及新观察位的RTX静态取景。后续旧帧不作为新动作的结果。</p>
<div class="grid"><div class="card">盆体检出<br><b>{reference['basin']['detections']}/77</b></div><div class="card">无前缘盆体路线<br><b>{sum(p['selected'] for p in basin_free)}/{len(basin_free)}</b></div>
<div class="card">原生认证前进候选<br><b>通行{len(forward)} / 视觉{len(visual_forward)}</b></div><div class="card">新观察位有深度检测<br><b>{static_good}/{len(static['records'])}</b></div></div>
<h2>检测与近处确认</h2>
<p>固定提示词 <code>sink basin</code>，保持0.45阈值，未使用水龙头或架子配对。盆体检出{reference['basin']['detections']}/77；原存档水龙头检出{reference['faucet']['detections']}/77。这里是请求输出数，77张并非逐张标注的可见正例集合，不能当作召回率。盆体停稳提交源为{[r['sequence'] for r in reference['basin']['commits']]}，原水龙头为{[r['sequence'] for r in reference['faucet']['commits']]}。</p>
<p>第一次近处观察窗口97.8–99.7秒内，盆体停稳提交为{sum(r['committed'] for r in near)}。98.2与98.7秒均未检出，后续102.7与105.7秒的提交来自旧策略实际转向后的其他状态，不能算作新方案在原位等待成功。</p>
<img src="{data(OUT/'basin_masks.png')}" alt="历史真实RGB上的新盆体掩码">
<img src="{data(OUT/'perception_timeline.png')}" alt="全部77次检测和停稳提交时序">
<h2>重新选观察位并静态取景</h2>
<p>79.0秒原地图中，基于78.7秒盆体粗定位，当前距离为{read(OUT/'static_view_plan.json')['selected']['radius_m']:.3f}米，因此按“已在范围内可原地观察”的设计选当前位置面向盆体。盆体与水龙头参考点不同，不能把旧水龙头轨迹的漏检直接归因于新观察位。</p>
<p>{static_text}。这些相机图像由Sim6.2 RTX新渲染，保留原相机内参、场景与材质；仅假定相机到达所选位置，没有执行路线，也没有验证连续双帧停稳确认。</p>
<p>两张静态图经人工只读复核，盆体清楚可见。盆体中央小区域分别有{depth_review['records'][0]['registered_valid_depth_returns']}、{depth_review['records'][1]['registered_valid_depth_returns']}个有效注册深度点，中位深度为{depth_review['records'][0]['median_depth_camera_z_m']:.3f}、{depth_review['records'][1]['median_depth_camera_z_m']:.3f}米。这两个漏检样本存在可用深度，不能解释为相机量程不足；人工区域仅用于诊断，没有提供给模型或策略。</p>
<p>26层USD组成核验通过，26项材质绑定与39份shader网络与v27一致。每张请求核验138个整机后代矩阵，均通过。材质来源保持不等于完成物理反射率验收。</p>
<img src="{data(OUT/'observation_map.png')}" alt="原因果地图上的盆体与1.5米观察区">
<img src="{data(OUT/'static_observation_views.png')}" alt="新观察位RTX静态图像与新盆体掩码">
<h2>移除前缘后的规划与指令</h2>
<p>对照保持同一地图和同一旧前缘几何，分别换用水龙头、盆体参考点，再比较前缘停靠枚举与无前缘径向规划。无前缘分支保留原规划圆、17.5毫米路线储备、原机身余量、定位等待以及原生全部提前制动检查。路线可达、当前动作可认证、最终到达是三个不同结论。</p>
<p>在有完整旧前缘对照的{len(paired_ids)}个盆体状态中，原分支找到{sum(p['selected'] for p in old_basin)}条路线，无前缘分支找到{sum(p['selected'] for p in basin_free if p['sequence'] in paired_ids)}条。另有78.8秒的粗定位探针，合计7个盆体状态。7个中{len(localization_wait)}个保留原日志中的旋转→平移定位等待，通行指令返回零；102.8秒有一条局部视觉前进候选通过机身与全部制动检查，但没有经过完整运行调度或实际执行。旧日志里的等待状态不能证明新策略也会持续等待。</p>
<div class="scroll"><table><thead><tr><th>旧时间</th><th>目标</th><th>分支</th><th>目标源</th><th>路线</th><th>当前指令[m/s,rad/s]</th><th>结果与边界</th></tr></thead><tbody>{table}</tbody></table></div>
<h2>同步诊断视频</h2><p>左：旧v27实际执行RGB。右：同帧深度、新离线盆体SAM及其真实来源时间、原近期/长期二维地图。地图和SAM均只使用该画面时刻已存在的来源。960×360、5fps、31秒，直接嵌入。<b>这不是新策略执行视频。</b></p>
<video controls preload="metadata" playsinline src="{data(OUT/'diagnostic_replay.webm','video/webm')}"></video>
<h2>验收边界</h2><p>16/16局部行为检查通过；因果地图是否逐格一致：{exp['same_maps_passed']}。当前原型仅提供局部探针，尚未作为新版本注册并运行完整状态机；完整裁切掩码的关联入口、实际退后/换位、停靠终点精度均未验收。原默认v17、冻结候选、历史报告及评测登记保持。</p>
<p>静态取景、旧状态中的可认证指令都不足以证明闭环成功。移除前缘的收益应由上表判断，盆体检测连续性应由完整时序和新观察位图像判断。</p>
<details><summary>机器可读摘要</summary><pre>{esc(json.dumps(conclusion,ensure_ascii=False,indent=2))}</pre></details>
<details><summary>原型与数据边界</summary><pre>{esc(json.dumps(exp['limitations'],ensure_ascii=False,indent=2))}</pre></details>
</main></html>'''
    (OUT/'index.html').write_text(body)
    write(OUT/'report_validation.json',dict(built=True,html_sha256=hashlib.sha256((OUT/'index.html').read_bytes()).hexdigest(),
        inline_images=4,inline_videos=1,external_assets=0,summary=conclusion))
    print(json.dumps(conclusion,ensure_ascii=False))

if __name__=='__main__':main()
