"""Build an offline interactive preregistration report, never invent results."""
import base64
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / 'classroom_scene/maps/scanned_kitchen_v1'
OUT = ROOT / 'classroom_scene/evaluations/kitchen20_v1'


def uri(path):
    return 'data:image/' + ('jpeg' if path.suffix == '.jpg' else 'png') + ';base64,' + base64.b64encode(path.read_bytes()).decode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    if (out/'index.html').exists():
        raise ValueError('Use a new report directory; archived reports are immutable')
    manifest = json.loads(args.cases.read_text())
    layout = json.loads((MAP/'layout.json').read_text())
    preflight = json.loads((out/'setup_check/native_preflight.json').read_text())
    assert preflight['passed'] and preflight['case_count']==20
    assert preflight['suite_revision']==manifest['revision']
    photos = {c['id']: uri(out/'setup_check'/(c['id']+'.jpg')) for c in manifest['cases']}
    data = json.dumps(dict(manifest=manifest,layout=layout,preflight=preflight,photos=photos),ensure_ascii=False).replace('</',r'<\/')
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>新教室厨房 · 20 例评测基准</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#182b3c;font:15px/1.65 system-ui,sans-serif}main{max-width:1440px;margin:auto;padding:24px}h1{font-size:28px;margin:0}h2{font-size:20px}p{margin:8px 0 14px}.muted{color:#5a6a77}.cards{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}.card{background:white;border:1px solid #dbe4eb;border-radius:12px;padding:14px 20px;flex:1;min-width:140px}.card strong{font-size:25px;display:block}.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:20px}section{background:white;border-radius:14px;padding:20px;margin-bottom:20px;box-shadow:0 2px 10px #16304708}canvas{display:block;width:100%;height:auto;background:#fafcff;border:1px solid #d8e1e8;border-radius:10px}img{width:100%;border-radius:10px;display:block}select,button{font:inherit;padding:7px 12px;border:1px solid #b9cad8;border-radius:7px;background:white;max-width:100%}button{cursor:pointer}button[aria-pressed=true]{background:#dbeafe}label{display:inline-block;margin:7px 12px 7px 0}.table-wrap{overflow:auto}table{border-collapse:collapse;min-width:850px;width:100%;font-size:14px}th,td{text-align:left;border-bottom:1px solid #e2e9ee;padding:9px}tr[data-id]{cursor:pointer}tr.selected{background:#e8f2ff}a{color:#135db2}.badge{background:#e8f4ec;color:#216741;padding:2px 7px;border-radius:5px}.pending{color:#825b14}.note{border-left:4px solid #e5aa41;padding:8px 14px;background:#fff9e9}#detail{min-height:5em}.legend{font-size:13px}.blue{color:#296aca}.orange{color:#a15a14}.green{color:#26715b}code{word-break:break-all}#caseHeading{margin-top:0}@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:12px}section{padding:14px}h1{font-size:24px}}
</style><main><h1>新教室厨房 · 20 例评测基准</h1>
<p class="muted">当前地图 scanned_kitchen_v1 · 已确认的 v4 布局 · 固定随机种子 2026110801 · 原 Femto RGB-D／SAM3.1／v18 冻结策略</p>
<div class="cards"><div class="card"><strong>8</strong>门／黑板侧随机起步</div><div class="card"><strong>12</strong>工作区真实连续转移</div><div class="card"><strong>20 / 20</strong>起点物理预检通过</div><div class="card"><strong>0 / 20</strong>已执行导航任务</div></div>
<p class="note">本页展示任务配置和真实起点 RGB。蓝色区域通过净空及地面支撑预检；这不表示导航已通过。虚线仅说明任务关系，不是规划器生成的路径。原门口09的历史成绩不属于此地图。</p>
<div class="grid"><section><h2>任务平面图</h2><label>选择任务 <select id="caseSelect"></select></label><label><input id="showAll" type="checkbox" checked>显示全部起点</label><label><input id="showRadius" type="checkbox" checked>0.50 米环视范围</label><canvas id="map" width="1000" height="760" aria-label="新教室任务平面图"></canvas>
<p class="legend"><span class="blue">蓝框：经检查的随机区域</span> · <span class="green">绿点：目标参考操作位</span> · <span class="orange">橙虚线：任务转移关系</span><br>黑板位于图上方，门位于右侧墙；图中坐标为教室局部米制坐标。</p></section>
<section><h2 id="caseHeading"></h2><div id="detail"></div><img id="startPhoto" alt="当前任务真实 Femto RGB 起点视角"><p class="muted">真实原生渲染，17 盏灯 EV+6；ISO 200、f/5、1/50 秒，关闭自动曝光。不同随机初始朝向可能先看到墙面，环视后才开始寻找目标。</p><button id="prev">上一例</button> <button id="next">下一例</button></section></div>
<section><h2>20 例任务清单</h2><label>筛选 <select id="filter"><option value="all">全部 20 例</option><option value="cold">随机起步 8 例</option><option value="transfer">连续转移 12 例</option></select></label><button id="download">下载任务 JSON</button><div class="table-wrap"><table><thead><tr><th>编号</th><th>任务</th><th>教室起点 x / y（m）</th><th>初始朝向</th><th>源工作区</th><th>目标</th><th>起点预检</th><th>导航结果</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section><h2>起点与连续转移条件</h2><p>门／黑板侧的随机区域：x ∈ [7.90, 8.75] m，y ∈ [1.15, 2.05] m；初始朝向覆盖 −180°～180°。检查覆盖整块区域外扩 0.51 m、离地 20 mm～1.15 m 的空间，并验证原扫描地面的连续支撑。机器人连同 65 mm 物理检查余量的全朝向包围半径约 0.467 m。每个起点另通过 181 个朝向的原生 PhysX 重叠检查及 0.50 m 起点净空检查。</p>
<p>12 个转移任务覆盖冰箱、案板、洗手架之间全部 6 个有向组合，各两次。每例先从独立随机起点自主到达源工作区；真正的“转移触发点”是本次实际到达并停稳的位置，再沿用当次实测地图和定位前往目标，中间不传送、不预置旧地图。源工作区未到达或不满足原评分，则整例不能通过。</p>
<p>每例总预算保持 120 仿真秒，启动预算 45 秒，源工作区准备过程计入总预算。严格到达仍要求实体前缘距目标操作面 7.5～18 cm、切向偏差 ≤8 cm、偏航 ≤3°，且两段均通过、零接触。固定起点证书不随机器人移动；GT 只用于设置和事后评分，策略只使用 RGB-D、语义任务类别与原有固定起点证书。</p>
<p>预检采用固定姿态与重叠查询，未执行轮驱整圈环视、SAM 检测或完整导航。正式运行仍会重新验证起点，并要求当前冻结源码的严格工程检查通过。</p></section>
<section><h2>当前场景</h2><img src="__OVERVIEW__" alt="已确认的厨房角落真实渲染"><p>两张工作台、原小冰箱、案板、独立洗手架的位置与尺寸沿用已确认布局；冰箱门保持关闭。主评测使用 isaac_sim 导出，high_detail 保留作同布局画质对照，mobile 不参与。</p>
<p><a href="../../maps/scanned_kitchen_v1/navigation.usda">当前带机器人评测场景</a> · <a href="../../maps/scanned_kitchen_v1/cases20.json">20 例原始任务</a> · <a href="../../maps/scanned_kitchen_v1/geometry_preflight.json">整区域几何检查</a> · <a href="setup_check_v2/native_preflight.json">20 起点物理检查</a> · <a href="../../current_evaluation.json">当前评测登记</a> · <a href="cleanup_receipt.json">旧地图清理回执</a></p></section>
</main><script>const D=__DATA__;const cases=D.manifest.cases;let active=0;
const $=id=>document.getElementById(id);const label=key=>key?D.manifest.station_definitions_eval_only[key].label:'—';
function draw(){const c=$('map'),g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);const s=88,ox=65,oy=55;const X=x=>ox+x*s,Y=y=>oy+y*s;
g.fillStyle='#edf1f4';g.fillRect(X(0),Y(0),9.842*s,6.686*s);g.strokeStyle='#687c8c';g.lineWidth=3;g.strokeRect(X(0),Y(0),9.842*s,6.686*s);
g.font='16px system-ui';g.fillStyle='#61788a';g.fillText('黑板侧  y = 0',X(3.5),Y(-.24));g.fillText('门侧',X(9.15),Y(.45));g.fillText('+X → 门侧',X(7.3),Y(7.2));g.fillText('+Y ↓',X(-.52),Y(3.2));
g.fillStyle='#264c40';g.fillRect(X(1.9735),Y(.0875),5.945*s,Math.max(.045*s,6));
for(const o of [...D.layout.structural_obstacles,...D.layout.objects]){g.fillStyle=o.id==='MiniFridge'?'#527fad':o.id==='CuttingBoard'?'#bc8b4f':o.id==='Sink'?'#7a9f9d':o.id==='existing_side_column'?'#6e7885':'#b3bfc7';g.fillRect(X(o.minimum_m[0]),Y(o.minimum_m[1]),o.size_m?o.size_m[0]*s:(o.maximum_m[0]-o.minimum_m[0])*s,o.size_m?o.size_m[1]*s:(o.maximum_m[1]-o.minimum_m[1])*s);}
g.fillStyle='#377de821';g.strokeStyle='#307bd1';g.lineWidth=2;g.setLineDash([7,5]);g.fillRect(X(7.9),Y(1.15),.85*s,.9*s);g.strokeRect(X(7.9),Y(1.15),.85*s,.9*s);g.setLineDash([]);
const a=cases[active];if($('showAll').checked){g.fillStyle='#4981b580';for(const v of cases){g.beginPath();g.arc(X(v.start_room_xy_m[0]),Y(v.start_room_xy_m[1]),4,0,Math.PI*2);g.fill();}}
for(const [key,t] of Object.entries(D.manifest.station_definitions_eval_only)){g.fillStyle='#23765b';g.beginPath();g.arc(X(t.room_arrival_xy[0]),Y(t.room_arrival_xy[1]),7,0,Math.PI*2);g.fill();g.font='15px system-ui';g.fillText(t.label,X(t.room_arrival_xy[0]+.14),Y(t.room_arrival_xy[1]-.07));}
const p=a.start_room_xy_m;g.strokeStyle='#246ab9';g.lineWidth=2;if($('showRadius').checked){g.beginPath();g.arc(X(p[0]),Y(p[1]),.5*s,0,Math.PI*2);g.stroke();}g.fillStyle='#1f5fab';g.beginPath();g.arc(X(p[0]),Y(p[1]),7,0,Math.PI*2);g.fill();g.beginPath();g.moveTo(X(p[0]),Y(p[1]));g.lineTo(X(p[0]+.35*Math.cos(a.start_room_yaw_rad)),Y(p[1]+.35*Math.sin(a.start_room_yaw_rad)));g.stroke();
let source=a.source_station?D.manifest.station_definitions_eval_only[a.source_station].room_arrival_xy:p,target=D.manifest.station_definitions_eval_only[a.target].room_arrival_xy;
if(a.source_station){g.strokeStyle='#8495a4';g.setLineDash([3,7]);g.beginPath();g.moveTo(X(p[0]),Y(p[1]));g.lineTo(X(source[0]),Y(source[1]));g.stroke();}g.strokeStyle='#b57526';g.lineWidth=3;g.setLineDash([10,7]);g.beginPath();g.moveTo(X(source[0]),Y(source[1]));g.lineTo(X(target[0]),Y(target[1]));g.stroke();g.setLineDash([]);g.fillStyle='#5b6e7d';g.font='14px system-ui';g.fillText('虚线为任务关系，非可执行规划路径',X(3.2),Y(6.3));}
function select(i){active=(i+cases.length)%cases.length;const a=cases[active];$('caseSelect').value=a.id;$('caseHeading').textContent=a.id+' · '+a.task_zh;$('detail').innerHTML='<p><span class="badge">起点预检通过</span> <span class="pending">完整导航：未运行</span></p><p>随机起点 ('+a.start_room_xy_m.map(x=>x.toFixed(3)).join(', ')+') m，朝向 '+(a.start_room_yaw_rad*180/Math.PI).toFixed(1)+'°。'+(a.source_station?'先自主到达'+label(a.source_station)+'，由实际到达姿态触发转移到'+label(a.target)+'。':'环视后自主寻找'+label(a.target)+'。')+'</p>';$('startPhoto').src=D.photos[a.id];for(const r of document.querySelectorAll('tr[data-id]'))r.classList.toggle('selected',r.dataset.id===a.id);draw();}
function rows(){const f=$('filter').value;$('rows').innerHTML=cases.filter(a=>f==='all'||(f==='transfer')===!!a.source_station).map(a=>'<tr data-id="'+a.id+'" tabindex="0"><td>'+a.id+'</td><td>'+a.task_zh+'</td><td>'+a.start_room_xy_m.map(x=>x.toFixed(3)).join(' / ')+'</td><td>'+(a.start_room_yaw_rad*180/Math.PI).toFixed(1)+'°</td><td>'+label(a.source_station)+'</td><td>'+label(a.target)+'</td><td>通过</td><td>未运行</td></tr>').join('');for(const r of document.querySelectorAll('tr[data-id]')){r.onclick=()=>select(cases.findIndex(a=>a.id===r.dataset.id));r.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();r.click();}};}select(active);}
$('caseSelect').innerHTML=cases.map(a=>'<option value="'+a.id+'">'+a.id+' '+a.task_zh+'</option>').join('');$('caseSelect').onchange=e=>select(cases.findIndex(a=>a.id===e.target.value));$('showAll').onchange=draw;$('showRadius').onchange=draw;$('filter').onchange=rows;$('prev').onclick=()=>select(active-1);$('next').onclick=()=>select(active+1);$('download').onclick=()=>{const b=new Blob([JSON.stringify(D.manifest,null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='scanned_kitchen20_v1.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);};rows();</script></html>'''
    html = html.replace('__DATA__',data).replace('__OVERVIEW__',uri(ROOT/'classroom_scene/designs/scanned_kitchen_corner_20261108_v4/corner.png'))
    region=manifest['start_region_room_xy_m']
    html=html.replace('新教室厨房 · 20 例评测基准','黑板中心启动区 · 20 例评测基准')
    html=html.replace('门／黑板侧随机起步','黑板中心前随机起步')
    html=html.replace('门／黑板侧的随机区域：x ∈ [7.90, 8.75] m，y ∈ [1.15, 2.05] m；',
        f'黑板中心前随机区域：x ∈ [{region[0][0]:.3f}, {region[1][0]:.3f}] m，y ∈ [{region[0][1]:.2f}, {region[1][1]:.2f}] m；')
    html=html.replace('当前地图 scanned_kitchen_v1 ·',f"当前地图 scanned_kitchen_v1 · 任务 {manifest['revision']} ·")
    html=html.replace("g.fillRect(X(7.9),Y(1.15),.85*s,.9*s);g.strokeRect(X(7.9),Y(1.15),.85*s,.9*s);g.setLineDash([]);",
        "const region=D.manifest.start_region_room_xy_m;g.fillRect(X(region[0][0]),Y(region[0][1]),(region[1][0]-region[0][0])*s,(region[1][1]-region[0][1])*s);g.strokeRect(X(region[0][0]),Y(region[0][1]),(region[1][0]-region[0][0])*s,(region[1][1]-region[0][1])*s);g.strokeStyle='#87919d';g.strokeRect(X(7.9),Y(1.15),.85*s,.9*s);g.setLineDash([]);g.fillStyle='#697888';g.fillText('原门前启动区',X(7.65),Y(2.35));g.fillStyle='#246ab9';g.fillText('新版启动区',X(region[0][0]-.15),Y(region[1][1]+.3));")
    html=html.replace('蓝框：经检查的随机区域','蓝框：新版随机区域 · 灰框：原门前区域')
    html=html.replace('../../maps/scanned_kitchen_v1/cases20.json','../../tasks/scanned_kitchen_blackboard_v2/cases20.json')
    html=html.replace('../../maps/scanned_kitchen_v1/geometry_preflight.json','../../tasks/scanned_kitchen_blackboard_v2/geometry_preflight.json')
    html=html.replace('setup_check_v2/native_preflight.json','setup_check/native_preflight.json')
    html=html.replace('<a href="cleanup_receipt.json">旧地图清理回执</a>',
        '<a href="../../evaluations/kitchen20_v1/index.html">原门前启动区预检与任务</a>')
    html=html.replace("a.download='scanned_kitchen20_v1.json'", "a.download='scanned_kitchen20_v2.json'")
    note=('<section><h2>本次起点优化</h2><p>原20个随机样本统一向工作区平移3.379米，纵向位置和随机朝向逐例保留。'
        '家具、地图、灯光、目标、120秒总预算及45秒启动预算、原停靠评分均保持。'
        '到首个工作区的直线距离预计缩短约3.1～3.4米；26～40秒的节省为条件估算，尚无新版导航实测。'
        '12例转移仍须自主到达源工作区，再从实际停稳位置触发下一目标。</p>'
        '<p>本页20张照片来自新版起点，物理预检20/20。轮驱环视0、SAM调用0、完整导航0；'
        '原门前启动区的14次跨版本执行保留在旧条件下，未计入新版成绩。</p>'
        '<p>首次设置预检因未加载图形驱动运行时而未取得图像；'
        '<a href="setup_check_initial_failed/failure.json">原失败</a>与日志保留。'
        '第二次在发现CUDA未按单卡隔离时主动中止，'
        '<a href="setup_check_cuda_unisolated_aborted/startup_aborted.json">中止记录</a>保留。'
        '完成单卡隔离后执行本页预检，未更换起点或放宽导航阈值。</p></section>')
    html=html.replace('</main>',note+'</main>')
    (out/'index.html').write_text(html)
    print(json.dumps(dict(report=str(out/'index.html'),cases=20,navigation_runs=0)))


if __name__ == '__main__':
    main()
