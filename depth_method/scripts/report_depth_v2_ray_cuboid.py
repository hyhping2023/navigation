"""Standalone old-video / new-map causal comparison, never a new-run report."""
import argparse,base64,gzip,hashlib,json,re,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method/scripts'),str(ROOT/'depth_method'),str(ROOT/'our_method')]
from report_depth_v2_full_height import template_for_single_map
from report_depth_v2_task_navigation import png

def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def build(root):
    old=ROOT/'depth_method/outputs/depth_v2_full_height_20261104_v1/Full_Height_Navigation_Report.html';source=old.read_text()
    datasets=[];movies=[];reports=[];manifest=[]
    for i,name in enumerate(['door_cold_start_05','station_transfer_continuous_session_01']):
        raw=re.search(r'id="payload-'+str(i)+r'">(.*?)</script>',source,re.S).group(1)
        data=json.loads(gzip.decompress(base64.b64decode(raw)));movie=re.search(r'id="video-'+str(i)+r'">(.*?)</script>',source,re.S).group(1)
        result=read(root/'replay'/name/'report.json');reports.append(result)
        data['summary']['ray_replay']=result;data['summary']['video_scope']='previous_v1_run_not_new_execution'
        for snap in data['snapshots']:
            path=root/'replay'/name/'maps'/f"{snap['sequence']:06d}.npz"
            with np.load(path) as z:
                state=np.where(z['single_occupied'],2,np.where(z['single_free'],1,0)).astype(np.uint8)
                colors=np.array([[222,227,233],[106,211,171],[229,91,91]],np.uint8)
                snap['layers'].append(png(colors[state].transpose(1,0,2)[::-1]))
                queries=json.loads(str(z['queries_json']));snap['ray_queries']=queries
                chosen=next((q for q in queries if q['role']=='old_planning_waypoint'),None)
                if chosen is None:chosen=next((q for q in queries if q['role']=='forward_0p6m'),None)
                snap['ray_route']=None if chosen is None else chosen['route']
                snap['ray_comparison']=next(c for c in result['comparisons'] if c['sequence']==snap['sequence'])
        s=data['summary'];manifest.append(dict(index=i,name=name,strict=s['strict'],practical=s['practical'],collision=s['contacts'],outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames']))
        datasets.append(data);movies.append(movie)
    t=template_for_single_map()
    edits={
      '完整高度单图 · 两个旧失败案例复测':'完整高度射线图 · 同一旧观测对照',
      '深度 V2 · 完整高度单图闭环':'深度 V2 · 射线规则旧数据审阅',
      '已完成原生运行':'复用的旧运行',
      '紫框：最近一次查询的缺证据位置（查询姿态见详情）':'紫框：旧版拒绝的位置，可与新图对照',
      '当前目标、路径与控制信息':'旧控制记录与新路线查询',
      '原评分严格通过':'旧执行严格通过',
      '原评分实用通过':'旧执行实用通过',
      '独立碰撞评估命中':'旧执行碰撞评估',
      'DEPTH V2 / FULL HEIGHT / TWO NATIVE REGRESSIONS':'DEPTH V2 / RAY-COLUMN RULE / CAUSAL REPLAY',
      '独立候选 rgbd-v2-full-height-single-map-dev-v1 · 本轮两次新Isaac仿真；本报告导出本身不增加导航执行。':'独立候选 rgbd-v2-full-height-ray-map-dev-v2 · 旧轨迹因果回放；新增闭环执行0次。视频与SAM检测均来自上一版。',
      '二维图直接复用当时保存的完整高度规划单图；只保留41.321～1035毫米范围内的障碍终点，范围以下及以上的点不投影。黄色车体为当前USD核验后的完整长方体。绿色仍需整车矩形、转向与提前制动检查。':'左图为上一版实存地图，右图由相同RGB-D和当时SLAM位姿重建。只把41.321～1035毫米内的实测终点投为红色；射线在此高度范围内穿过的格子可为绿色。黄色框是当前USD车体包络。',
      '两张线框界定41.321～1035毫米完整高度。射线只作观测示意；一条射线穿过不等于整列自由。单图来自完整像素计算，点云显示抽样不影响规划。':'两张线框界定41.321～1035毫米。射线绿色部分在高度范围内，可提供二维通行证据；范围内终点标红。任一实测障碍优先，未被有效射线穿过的格子仍未知。点云显示抽样不影响全像素规划。',
      '绿色：完整高度已证自由':'绿色：射线穿过且无在期障碍终点',
      '<section class="card"><h2>唯一实际规划地图 · Z = 41.321～1035 mm</h2><canvas id="base" style="height:530px"></canvas><p id="baseCount" class="muted"></p></section>':'<div class="split"><section class="card"><h2>旧图：20层全部证明</h2><canvas id="base"></canvas><p id="baseCount" class="muted"></p></section><section class="card"><h2>新图：射线穿过即自由 · 离线重算</h2><canvas id="upper"></canvas><p id="upperCount" class="muted"></p></section></div>',
      "['base']":"['base','upper']",
      'const box=data.clouds.boxes[k];':'const box=data.clouds.boxes[0];',
      "line(snapshot.route?.path,'#009bd0',[5,4]);":"line((k?snapshot.ray_route:snapshot.route)?.path,k?'#ed8d22':'#009bd0',[5,4]);",
      "mapPixels.forEach((p,k)=>{if(!p)return;":"mapPixels.forEach((p,k)=>{if(!p||k!==1)return;",
      "$('caseResult').textContent=s.outcome+":"$('caseResult').textContent='旧执行结果（非新版成绩）：'+s.outcome+",
      "'运动因果回放：'":"'旧执行的原凭证：'",
      "continuous_transit:snapshot.transit":"continuous_transit:snapshot.transit,new_ray_map:snapshot.ray_comparison,new_ray_queries:snapshot.ray_queries",
      '叠加实际单图（显示于下界）':'叠加新射线图（显示于下界）',
      '原图统计：自由 ':'本图统计：绿色 ',
    }
    for a,b in edits.items():
        if a not in t:raise ValueError('Missing template replacement '+a[:80])
        t=t.replace(a,b)
    ray_old="path([origin,end],'#8cb6ca44',1);for(const z of[])"
    ray_new="""path([origin,end],'#8cb6ca44',1);const dz=end[2]-origin[2];let low=0,high=1;if(Math.abs(dz)>1e-14){const aa=(.04132135957479477-origin[2])/dz,bb=(1.035-origin[2])/dz;low=Math.max(0,Math.min(aa,bb));high=Math.min(1,Math.max(aa,bb))}else if(origin[2]<.04132135957479477||origin[2]>1.035)high=-1;if(high>low){const p=t=>origin.map((x,k)=>x+t*(end[k]-x));path([p(low),p(high)],'#63f3b9bb',1.5)}const ev=project(end);ctx.fillStyle=end[2]>=.04132135957479477&&end[2]<=1.035?'#ff6868':'#97a3ad';ctx.fillRect(ev[0]-2,ev[1]-2,4,4);for(const z of[])"""
    assert ray_old in t;t=t.replace(ray_old,ray_new)
    tests=read(root/'offline_source/offline_only_receipt.json')['engineering_tests_passed']
    rows=[]
    for r in reports:
        last=r['comparisons'][-1];q=next(q for q in r['queries'] if q['sequence']==r['queries'][0]['sequence'] and q['role']=='forward_0p6m')
        rows.append(f"<tr><td>{r['case']}</td><td>{r['source_frames']}</td><td>{last['old_free']} → {last['new_free']}</td><td>{last['old_hit']} → {last['new_hit']}</td><td>{'完整' if q['route']['complete'] else '未完整'} / {q['route']['progress_m']:.3f} m</td><td>{r['regular_map_ms']['p50']:.1f} ms</td></tr>")
    summary='''<section class="card"><h2>这次修正了什么</h2><p><strong>有实测射线穿过该XY格的高度区间，且该格没有在期障碍终点，就作为绿色用于规划。</strong>先裁剪三维射线到41.321～1035毫米，再计算穿过的二维格子。全部有效深度终点都参与判障碍，红色优先；地板下界以下、顶端以上的点不投成障碍，也不把射线终点后方标绿。没有有效射线证据仍是灰色。</p><p>20层完整体积证明已从新分支移除。绿色是用户指定的射线通行规则，不代表整列体积每一点都已被测空。继续用完整车体矩形、4厘米水平余量、转向扫掠、当前定位支持、原生租约和全部提前制动检查；固定起点证书不随车移动、不写绿图。阶段二三无倒车，原速度及评分不变。</p><p>以下是两个旧失败案例的原始观测因果回放，<strong>新增导航闭环0次、模型调用0次</strong>。新图和路线查询没有驱动视频中的机器人，视频、轨迹、SAM检测和原始0/2成绩均属于上一版；不能据此宣称新版导航成功。只验证相同观测能否形成地图和几何路线；替代路线尚未检验沿途新的定位与感知。</p><div style="overflow:auto"><table style="border-spacing:12px;text-align:left"><tr><th>旧案例</th><th>帧数</th><th>末帧绿色格</th><th>末帧障碍格</th><th>阶段二首帧0.6米前向查询</th><th>重算建图中位</th></tr>'''+''.join(rows)+f'''</table></div><p>本次全量检查 {tests}/1018 项通过，2项既有控制进程时序检查未通过；新旧地图相关33项检查通过。原生准备门未通过，本轮只做离线重算。两例保存快照逐格比较障碍是否相同，并按新图重放旧非零指令及全部提前制动；详细凭证在各例“审计”数据中。此处耗时来自旧输入回放，不是实机实时性或新导航提速验收。</p><p>下方蓝色实线是旧执行轨迹；旧图蓝色虚线是旧规划，新图橙色虚线是该时刻重新查询的候选。三维图显示时可打开“射线”，拖动旋转、滚轮缩放。视频、点云、SAM和两张地图已内嵌，无需外部资源。</p></section>'''
    benchmark=read(root/'paired_benchmark.json')
    old_ms=benchmark['summary']['old_volume'];new_ms=benchmark['summary']['new_ray']
    performance=f'<section class="card"><h2>计算量与剩余限制</h2><p>同6张原始深度帧，每张两轮交替顺序测试，共12对单帧建图查询。原20层证明中位 {old_ms["p50_ms"]:.1f} ms，新射线图 {new_ms["p50_ms"]:.1f} ms；P95为 {old_ms["p95_ms"]:.1f} → {new_ms["p95_ms"]:.1f} ms。编译版与NumPy回退在6张完整分辨率帧上逐格相同。计时不含构造、首次编译和整图重建，不是端到端导航速度。</p><p>完整旧时间线重算的三次SLAM历史重建仍需约29.8～30.8秒；普通帧P95约500～521毫秒。当前同步架构及两项未通过的控制进程时序检查仍限制实时性。原两例失败、评分、配置与源码快照保留，开发默认及发布版本没有改动。</p></section>'
    t=t.replace('<section class="card"><div class="toolbar"><label>分组 ',summary+performance+'<section class="card"><div class="toolbar"><label>分组 ')

    # Top metric cards are explicitly historical, not candidate scores.
    t=t.replace('严格成功','旧执行严格成功').replace('实用成功','旧执行实用成功')
    before,after=t.split('__PAYLOADS__');output=root/'Ray_Cuboid_Review.html'
    with output.open('w') as f:
        f.write(before)
        for i,(data,movie) in enumerate(zip(datasets,movies)):
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
            f.write(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            f.write(f'<script type="application/octet-stream" id="video-{i}">'+movie+'</script>\n')
        f.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False)))
    write(root/'report_receipt.json',dict(html=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),bytes=output.stat().st_size,old_report_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),new_native_runs=0,new_model_calls=0,embedded_old_video_cases=2,external_assets=False))
    print(str(output))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);build(p.parse_args().root.resolve())
