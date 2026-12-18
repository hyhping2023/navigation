"""Standalone explanation of recorded evidence and offline candidate queries."""
import base64
from collections import Counter
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'depth_method/outputs/nav3d_door05_speed_20261101_v1'
CASE=ROOT/'depth_method/outputs/nav3d_repair_v5_20261031_round49/native/door_cold_start_05'
sys.path.insert(0,str(Path(__file__).parent))
from nav3d_viewmaps import top_map


def data_image(image):
    buffer=io.BytesIO();image.save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def main():
    rows=[json.loads(line) for line in (CASE/'decisions.jsonl').read_text().splitlines()]
    frames=[]
    for sequence in [180,210,310,500,654]:
        row=rows[sequence]
        with np.load(CASE/'maps'/f'{sequence:06d}.npz') as m:
            path=np.array([r['estimated_pose_se2'] for r in rows[:sequence+1]])
            mapped=top_map(m,path,np.empty((0,2)),m['prior_anchor'])
            frames.append(dict(sequence=sequence,time_s=row['observation_time_s'],status=row['status'],
                green_columns=int(m['full_height_free'].sum()),
                partial_columns=int((m['observed_height_fraction']>0).sum()),
                rgb=data_image(Image.open(CASE/'rgb'/f'{sequence:06d}.png').resize((960,540))),
                map=data_image(mapped),blocker=row['blocking_volume']))
    comparisons=[]
    for filename in ['door210_mask_causes.json','door654.json','work300.json']:
        audit=json.loads((OUT/filename).read_text())
        comparisons.append(dict(case=audit['case'],time=audit['source_time_s'],variants=[
            dict(label=v['label'],route_m=v['route']['progress_m'],command=v['command'],
                after_optional_observation=v['guarded_command'],
                all_brakes=v['current_sweep_and_all_native_brakes_passed'],view=v['current_view_support'])
            for v in audit['variants']]))
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>门口05：平地、未知体积与规划速度</title><style>
body{margin:0;background:#101d2a;color:#deebf5;font:16px/1.7 system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:28px}h1{font-size:30px}h2{font-size:22px}.card{background:#192b3b;border:1px solid #34506a;border-radius:12px;padding:22px;margin:20px 0}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}img{width:100%;object-fit:contain;background:#142333}select{font-size:17px;padding:8px}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{overflow-wrap:anywhere}td,th{border-bottom:1px solid #405269;text-align:left;padding:9px}strong{color:#ffcc79}.ok{color:#85e5aa}.small{color:#b8cbdc;font-size:14px}pre{white-space:pre-wrap;max-height:300px;overflow:auto}@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:14px}table{font-size:13px}}</style>
<main><h1>门口05：眼前平地，为什么仍然停车？</h1>
<p>结论：显示层把“整列自由”画成绿色；机器人确有胸部高度的深度盲区；控制器又提前放弃了已经能够安全执行的前缀，并在补看失败后阻止任务重新规划。这三件事同时发生。</p>
<p class="small">依据 r49 原始 RGB-D 和决策记录。下方 r50 是因果旧帧回查，新增原生导航 0 次；没有使用 GT 或未来帧，不代表门口已成功。</p>
<section class="card"><h2>1. 看见地板，不等于测过整车需要的空间</h2><p>旧绿色要求离地 0.05–1.15 米、共 22 层粗体素全部自由。回环后历史自由又按查询恢复，所以绿色只是已物化的粗证据；精细车体证明、原固定起点先验没有涂进绿格。灰蓝不能直接读成障碍，也不能直接放行。</p>
<label>查看原录制时刻： <select id="frame"></select></label><p id="frameInfo"></p>
<div class="grid"><div><img id="rgb" alt="原始RGB画面"><p class="small">眼前地面来自原始相机画面；没有平面外推或深度补洞。</p></div><div><img id="map" alt="相机地图与实际缺口"><p class="small">绿格：已缓存全高度自由；绿线：同地图修订的已检查路线；紫线：旧路线／搜索建议；橙叉：缺自由证据的体积。线条不是整片可走区域，实际输出仍逐帧检查。</p></div></div>
<details><summary>这一帧的实际缺口记录</summary><pre id="blocker"></pre></details></section>
<section class="card"><h2>2. 门口失败链条</h2><table><tr><th>时间</th><th>实际记录</th><th>影响</th></tr>
<tr><td>18.1 s</td><td>环视交接</td><td>已进入第二阶段</td></tr>
<tr><td>21.0 s</td><td>搜索得到约 18 cm 前缀；4 s 外推在更远处缺 40 个样本</td><td>立即进入补看，没有执行普通任务前进</td></tr>
<tr><td>31.0 s</td><td>关键体积实测收益 0</td><td>设置“必须侧移补看”状态</td></tr>
<tr><td>49.9 s</td><td>18 cm 补看完成，仅周边 3 个自由样本；关键收益仍 0</td><td>侧向补看状态持续抢占任务规划</td></tr>
<tr><td>65.4 s</td><td>无认证进展结束，目标未确认</td><td>全程普通路线只搜索过一次；失败保持</td></tr></table>
<p>21.0 秒最早缺口位于 <strong>z=0.8875–1.0625 m</strong>。40 个样本逐一回查当时 211 帧，共 8440 次体积／来源配对：6714 次在相机后方或最小测距内，1726 次原始深度含无效像素，完整自由证明均为 0。本检查没有把问题归咎于自身返回过滤，也不把无回波当成最大量程自由。</p></section>
<section class="card"><h2>3. 已实现的速度候选</h2><p>对齐通道先做完整长扫掠（最多沿原 1.5 m 搜索范围）；受阻后只保留另外认证的短前缀。跟踪前视改为 30 cm，不逐个追逐 9 cm 网格点；原地转向与曲率切换仍保留。已有 12 cm 认证前进空间时，远处未知暂不抢占；补看无收益后，实测桌面任务可以重新搜索。</p>
<table><tr><th>旧帧</th><th>旧／新路径推进</th><th>旧／新最终前进指令</th><th>新指令检查</th></tr><tbody id="comparison"></tbody></table>
<p class="small">同图查询使用缓存，表中不报告算法墙钟加速倍数。实际原生指令未发出；这验证的是候选路径与输出资格，不是闭环到达或实机速度。</p></section>
<section class="card"><h2>4. 与雷达版的关系</h2><table><tr><th>项目</th><th>雷达 v8final 配置</th><th>深度候选</th></tr><tr><td>中间路段／搜索范围</td><td>0.7 m 分段、1.7 m 范围</td><td>保留 1.5 m 范围，增加长通道检查</td></tr><tr><td>跟踪前视</td><td>相关控制器 0.2–0.45 m</td><td>0.30 m，保留转向节点</td></tr><tr><td>平移速度</td><td>巡航 0.30 m/s；执行上限 0.35 m/s</td><td>仍为 0.12 m/s 上限，提高实际利用率</td></tr></table>
<p>门口旧阶段二每帧总计算中位 1.467 秒，仿真此时暂停物理。直接把上限调到雷达的 0.30 m/s 不能解决观测缺口，也不构成实时控制。当前已通过 446 项工程检查；完整新闭环、定位误差随速度变化和实机实时性尚未验证。</p></section>
</main><script>const FRAMES=__FRAMES__;const COMP=__COMP__;const $=q=>document.querySelector(q);
FRAMES.forEach((f,i)=>$('#frame').add(new Option(f.time_s.toFixed(1)+' s',i)));
function render(){const f=FRAMES[+$('#frame').value];$('#rgb').src=f.rgb;$('#map').src=f.map;$('#frameInfo').textContent=f.status+'｜绿色列 '+f.green_columns+'｜部分观测列 '+f.partial_columns;$('#blocker').textContent=JSON.stringify(f.blocker,null,2)}
$('#frame').value='1';$('#frame').onchange=render;render();
COMP.forEach(d=>{const a=d.variants[0],b=d.variants[1],tr=document.createElement('tr');tr.innerHTML='<td>'+d.case+' @ '+d.time+'s</td><td>'+(a.route_m*100).toFixed(1)+' / '+(b.route_m*100).toFixed(1)+' cm</td><td>'+a.after_optional_observation[0].toFixed(3)+' / '+b.after_optional_observation[0].toFixed(3)+' m/s</td><td class="ok">扫掠＋全部制动 '+(b.all_brakes?'通过':'拒绝')+'；视角支持 '+b.view.toFixed(2)+'</td>';$('#comparison').append(tr)});
window.doorSpeedQA={frames:FRAMES.length,comparisons:COMP.length,newNativeRuns:0};</script></html>'''
    document=document.replace('__FRAMES__',json.dumps(frames,ensure_ascii=False)).replace('__COMP__',json.dumps(comparisons,ensure_ascii=False))
    (OUT/'Door05_Diagnosis.html').write_text(document)
    (OUT/'comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    print(OUT/'Door05_Diagnosis.html')


if __name__=='__main__':main()
