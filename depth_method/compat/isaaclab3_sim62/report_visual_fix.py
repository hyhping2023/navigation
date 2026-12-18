"""Standalone factual before/after report for the two user-reported scene defects."""
import argparse
import base64
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    def data(path,mime):return 'data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode()
    geometry=json.loads((out/'geometry_validation.json').read_text())
    poses=[json.loads(p.read_text()) for p in sorted((out/'after/isaacsim_rtx').glob('*.pose_audit.json'))]
    assert geometry['passed'] and len(poses)>=440 and all(p['passed'] for p in poses)
    metal=json.loads((out/'metal_material_source_audit.json').read_text());assert metal['passed']
    old=out.parent/'kitchen20_sim62_20261115_v1'
    prior_metal=json.loads((old/'metal_material_source_audit.json').read_text())
    assert metal['original_material_shader_values']==prior_metal['original_material_shader_values']
    assert metal['metal_worktable_bindings']==prior_metal['metal_worktable_bindings']
    rows=[]
    captions=[('robot_000867','机器人到达洗手架附近，源轨迹 86.7 秒'),
              ('sink_oblique','洗手槽斜前方：龙头从靠机器人一侧转到远侧，出水口朝向接近方向'),
              ('sink_front','洗手槽正前方'),('robot_000434','同一次轨迹中段，源轨迹 43.4 秒'),
              ('robot_000000','同一次轨迹起始：原位置不应出现遗留上半身')]
    for label,caption in captions:
        imgs=[]
        for phase,title in [('before','修复前'),('after','修复后 · RTX')]:
            path=out/phase/'isaacsim_rtx'/(label+'.png')
            imgs.append(f'<figure><figcaption>{title}</figcaption><img src="{data(path,"image/png")}" alt="{caption} {title}" loading="lazy"></figure>')
        rows.append(f'<section><h2>{caption}</h2><div class="pair">'+''.join(imgs)+'</div></section>')
    backend=[]
    for name,title in [('isaacsim_rtx','Isaac Sim RTX'),('ovrtx','OVRTX'),('newton_warp','Newton Warp')]:
        backend.append(f'<figure><figcaption>{title}</figcaption><img loading="lazy" src="{data(out/"after"/name/"robot_000867.png","image/png")}" alt="{title} 修复场景实拍"></figure>')
    video=out/'after/isaacsim_rtx/corrected_visual_trajectory.webm'
    maximum=max(r['max_world_matrix_error'] for r in poses)
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>洗手槽朝向与机器人整体随动修复</title><style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#e4edf3;font:16px/1.75 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:26px}h1{font-size:30px;line-height:1.35}h2{font-size:20px}p{max-width:1100px}section{background:#192630;border:1px solid #34434e;border-radius:12px;padding:20px;margin:22px 0}figure{margin:0;min-width:0}figcaption{padding:8px;color:#c2d4df}img,video{display:block;width:100%;height:auto;border-radius:7px}video{max-width:1000px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.three{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.ok{color:#8ce8bd}.note{border-left:4px solid #efbc65;padding:12px 18px;background:#382f21}a{color:#9ad9ff}code{overflow-wrap:anywhere}table{border-collapse:collapse}td,th{border-bottom:1px solid #43515b;padding:9px 15px;text-align:left}@media(max-width:760px){main{padding:12px}.pair,.three{grid-template-columns:1fr}section{padding:12px}h1{font-size:25px}}
</style><main><h1>洗手槽朝向与机器人整体随动已修复</h1>
<p>2026-11-16 · Isaac Lab 3.0 / Isaac Sim 6.2 · 本页全部画面由仿真后端实际渲染，修复前后使用相同的历史物理位姿和观察相机。</p>
<p class="note">本次是场景与渲染同步修复。视频重放原 case03 的实际物理轨迹，新增导航 0、SAM 调用 0；它不是用修正后的 RGB-D 重新运行策略。上一轮 12 例与三后端成绩保持为修复前记录，不能作为修复后的成功率。</p>
<section><h2>两项修改</h2><p><strong>洗手槽：</strong>原洗手槽绕自身中心旋转 180°（原 USD yaw 90° → 270°），水龙头位于盆体远侧并朝向机器人接近方向。洗手架、台位和高度保持，原金属材质、黑色盆体、纹理与绑定保持。</p>
<p><strong>机器人：</strong>原同步只枚举普通网格，遗漏 SDK 上半身的实例化网格。现在同步 Base 和左右轮的刚体祖先，再显式更新整个 Fabric 变换层级，使底盘、支架、上半身、双臂和相机外壳共同随动。仅修改渲染服务，导航 PhysX 物理与 485 份 V17 冻结策略源码保持。</p></section>
'''
    html+=''.join(rows)
    html+=f'''<section><h2>完整轨迹的修复画面重放</h2><p>435 个原始物理位姿覆盖 0～86.7 仿真秒。跟随观察相机用于检查整机连接；以 640×360、5 fps 直接嵌入，时长约 87 秒。每次采样同时渲染原规格 RGB 与深度；降采样只用于报告视频。</p><video controls preload="metadata" src="{data(video,'video/webm')}"></video></section>
<section><h2>验证结果</h2><table><tr><th>检查</th><th>结果与范围</th></tr>
<tr><td>20 个原始起点</td><td class="ok">20/20，通过 181 朝向及 0.50 米起点圆盘检查，共 {sum(r['native_overlap_queries'] for r in geometry['cases'])} 次原生 PhysX 查询</td></tr>
<tr><td>家具包围尺寸</td><td>六件原家具前后世界包围盒最大变化 0 米；不表示所有内部三角形未改变</td></tr>
<tr><td>实例化部件随动</td><td class="ok">{len(poses)} 次采样，每次 {poses[0]['checked_descendants']} 个部件根节点，全部通过；完整世界矩阵最大误差 {maximum:.3g}</td></tr>
<tr><td>材质</td><td class="ok">26 项几何／子集绑定与 39 份 shader 网络相同；未改金属度、粗糙度、贴图和法线</td></tr>
<tr><td>原始记录</td><td>原 14 次正式闭环和失败记录保留；未重算成绩或将重放计作新导航</td></tr></table>
<p>原生几何检查只推进 1 个物理步初始化查询，不含轮驱导航；影像重放不推进导航物理。旧的启动区全域几何证明继续作为历史来源，修正后的原生净空检查见 <a href="geometry_validation.json">geometry_validation.json</a>。</p></section>
<section><h2>三后端的修正场景画面</h2><div class="three">{''.join(backend)}</div>
<p>RTX 与 OVRTX 的整机随动画面已核对。Newton Warp 仍有额外几何显示和金属／纹理表现缺陷，图中上方悬浮部件属于其后端显示问题；本次不将它标为等价、可替代的 RGB 成像后端。默认评测相机保持 RTX。</p></section>
<p><a href="../kitchen20_sim62_20261115_v1/index.html">上一轮完整报告（修复前的实际导航、视频与评分）</a> · <a href="delivery_receipt.json">本次修复回执</a></p></main></html>'''
    (out/'index.html').write_text(html)
    result=dict(completed=True,html_bytes=len(html.encode()),html_sha256=hashlib.sha256(html.encode()).hexdigest(),
        embedded_images=13,embedded_videos=1,trajectory_frames=435,pose_audits=len(poses),
        descendants_per_audit=poses[0]['checked_descendants'],maximum_world_matrix_error=maximum,
        material_shader_networks_identical=True,material_bindings_identical=True,
        navigation_runs=0,semantic_model_calls=0,old_navigation_results_rewritten=False,
        newton_warp_equivalent_image_quality_accepted=False)
    (out/'report_build.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
