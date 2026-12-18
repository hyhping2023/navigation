"""Offline report: actual single-map snapshots, full video and causal RGB-D clouds."""
import argparse,base64,gzip,hashlib,html,io,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method/scripts'),str(ROOT/'depth_method'),str(ROOT/'our_method')]
from report_depth_v2 import video
from report_depth_v2_task_navigation import png
from build_depth_v2_full36_embedded import measured_clouds,presentation_clock,sha
from report_depth_v2_surface_slices import presentation_fixes

def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def case_data(run,name,audit,partial_result=None):
    folder=run/'native'/name
    result=read(folder/'result.json') if partial_result is None else partial_result
    score=read(folder/'scoring_eval_only.json') if partial_result is None else dict(
        strict_success=None,practical_success=None,not_scored=True,reason='infrastructure_failure_before_complete_navigation')
    rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()];by_seq={r['observation_sequence']:r for r in rows}
    snapshots=[];excluded_snapshots=[];excluded_semantics=[]
    for path in sorted((folder/'maps').glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            seq=int(z['sequence'])
            if partial_result is not None and (seq not in by_seq or 'v2_height_projection_mode' not in z.files):
                excluded_snapshots.append(dict(path=path.name,sequence=seq,reason='uncommitted_or_incomplete_snapshot'))
                continue
            r=by_seq[seq]
            assert str(z['v2_height_projection_mode'])=='full_height_single_xy_map'
            state=np.where(z['single_occupied'],2,np.where(z['single_free'],1,0)).astype(np.uint8)
            colors=np.array([[222,227,233],[106,211,171],[229,91,91]],np.uint8)
            snapshots.append(dict(sequence=seq,time_s=float(z['time_s']),pose=z['pose'].tolist(),
                origin=z['origin'].tolist(),resolution=float(z['resolution']),size=state.shape[0],
                layers=[png(colors[state].transpose(1,0,2)[::-1])],stage=r['stage'],status=r['status'],command=r['command_vw'],
                task=r.get('task_navigation'),route=r.get('stage2_route'),semantic_calls=r['actual_semantic_calls'],
                blocker=r.get('blocking_volume'),map_stats=r['map'],
                transit=r.get('depth_v2',{}).get('continuous_transit')))
    semantics=[]
    for request in sorted((folder/'inference').glob('*.request.json')):
        req=read(request);stem=request.name.removesuffix('.request.json')
        if partial_result is not None and req['sequence'] not in by_seq:
            excluded_semantics.append(dict(sequence=req['sequence'],reason='source_after_last_committed_decision'))
            continue
        pixels=np.array(Image.open(folder/'inference'/req['rgb_name']).convert('RGB'),dtype=float)
        with np.load(folder/'inference'/f'{stem}.response.npz') as z:
            counts={}
            for key,color in [('surface_masks',[20,190,210]),('masks',[255,160,30])]:
                masks=z[key];counts[key]=len(masks)
                if len(masks):
                    mask=np.any(masks,axis=0);pixels[mask]=pixels[mask]*.55+np.asarray(color)*.45
            if 'identity_landmark_masks' in z:
                masks=z['identity_landmark_masks'];counts['identity_landmarks']=len(masks)
                if len(masks):
                    mask=np.any(masks,axis=0);pixels[mask]=pixels[mask]*.45+np.asarray([215,80,240])*.55
        im=Image.fromarray(np.uint8(pixels));im.thumbnail((640,360));buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=75)
        semantics.append(dict(sequence=req['sequence'],time_s=req['time_s'],counts=counts,
            image='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()))
    media=run.parent/'media';media.mkdir(exist_ok=True);vp=media/(name+'.mp4');uri,count=video(folder,vp)
    timings={}
    for key in ['mapping_s','semantics_s','planning_and_control_s','total_s']:
        values=[r['computation_timings_s'][key] for r in rows if key in r['computation_timings_s']]
        if values:timings[key]=dict(p50_ms=float(np.median(values)*1000),p95_ms=float(np.percentile(values,95)*1000),maximum_ms=float(max(values)*1000))
    first=lambda stage:next((r['observation_time_s'] for r in rows if r['stage']==stage),None)
    summary=dict(run=run.name,case=name,revision=result['policy_revision'],outcome=result['outcome'],
        strict=score['strict_success'],practical=score['practical_success'],contacts=(None if partial_result is not None else int(bool(result['contacts']) or result['outcome']=='collision')),
        sim_seconds=result['sim_seconds'],wall_seconds=result['wall_seconds'],frames=result['frames'],semantic_calls=result['semantic_calls'],
        stage2_s=first(2),stage3_s=first(3),maximum_center_distance_m=result['max_native_center_drift_m'],
        leg_results=result['leg_results'],timings=timings,lease_replay=audit['lease_replay'],
        final_scoring_eval_only=score,last_status=rows[-1]['status'],last_blocker=rows[-1].get('blocking_volume'),
        last_map=rows[-1]['map'],all_height_nominal=True,measurement_uncertainty_certified=False)
    data=dict(summary=summary,snapshots=snapshots,semantics=semantics,
        trace=[dict(time_s=r['observation_time_s'],pose=r['estimated_pose_se2'],stage=r['stage']) for r in rows],
        motion=[dict(t=r['observation_time_s'],stage=r['stage'],vw=r['receiver_applied_vw']) for r in rows])
    clouds,receipt=measured_clouds(folder,snapshots);data['clouds']=clouds
    if partial_result is not None:
        summary.update(complete_navigation=False,partial_execution=True,
            scoring_scope='unscored partial infrastructure failure; no full collision evaluation',
            native_source_case=str(folder))
    return presentation_clock(data,folder),uri.split(',',1)[1],dict(case=name,video_sha256=sha(vp),video_frames=count,
        partial_execution=partial_result is not None,excluded_snapshots=excluded_snapshots,
        excluded_semantics=excluded_semantics,**receipt)

def template_for_single_map():
    t=(ROOT/'depth_method/report_assets/full36_embedded.html').read_text()
    replacements={
        '深度 V2 · 36 例视频与切片点云':'深度 V2 · 完整高度单图闭环',
        'DEPTH V2 / ORIGINAL 36 CASES / OFFLINE REVIEW':'DEPTH V2 / FULL HEIGHT / TWO NATIVE REGRESSIONS',
        '独立候选 rgbd-v2-two-plane-native-dev-v6 · Isaac 仿真数据 · 无新增导航执行。':'独立候选 rgbd-v2-full-height-single-map-dev-v1 · 本轮两次新Isaac仿真；本报告导出本身不增加导航执行。',
        '二维图直接复用当时保存的规划地图，不把切面之外的点投影成占据。两个精确切面之外的完整高度不在本候选检查范围；机器人框体用于展示名义几何，底座最低 20 mm 为用户指定名义值。':'二维图直接复用当时保存的完整高度规划单图；只保留41.321～1035毫米范围内的障碍终点，范围以下及以上的点不投影。黄色车体为当前USD核验后的完整长方体。绿色仍需整车矩形、转向与提前制动检查。',
        '36 例导航 · 视频与双高度切片点云':'完整高度单图 · 两个旧失败案例复测',
        '36 / 36':'—','12 / 36':'—','2 / 36':'—',
        '<option value="door_cold_start">门口 · 12 例</option>':'<option value="door_cold_start">门口05</option>',
        '<option value="station_transfer_continuous_session">连续转移 · 12 例</option>':'<option value="station_transfer_continuous_session">连续转移01</option>',
        '<option value="desk_random_cold_start">课桌 · 6 例</option><option value="workarea_random_cold_start">操作区 · 6 例</option>':'',
        '可旋转三维实测点云与高度切面':'可旋转三维实测点云与完整高度区间',
        '仅查看两个高度附近的实测点':'仅显示41.321～1035 mm范围内的实测点',
        '130 / 650 mm 切面':'完整高度上下界',
        '叠加原二维地图':'叠加实际单图（显示于下界）',
        '<div class="toolbar"><label>切片显示半厚度':'<div class="toolbar" style="display:none"><label>切片显示半厚度',
        '两张线框是精确的 130 / 650 mm 切面。开启射线时，绿色小点只是采样射线在到达实测端点前的穿面位置。二维地图标签仍以原始全像素结果为准。':'两张线框界定41.321～1035毫米完整高度。射线只作观测示意；一条射线穿过不等于整列自由。单图来自完整像素计算，点云显示抽样不影响规划。',
        '<div class="split"><section class="card"><h2>底座实际规划地图 · Z = 130 mm</h2><canvas id="base"></canvas><p id="baseCount" class="muted"></p></section><section class="card"><h2>上身实际规划地图 · Z = 650 mm</h2><canvas id="upper"></canvas><p id="upperCount" class="muted"></p></section></div>':'<section class="card"><h2>唯一实际规划地图 · Z = 41.321～1035 mm</h2><canvas id="base" style="height:530px"></canvas><p id="baseCount" class="muted"></p></section>',
        "['base','upper']":"['base']",
        "[[.13,'#6ad3ab','底座 130 mm'],[.65,'#6db9f5','上身 650 mm']]":"[[.04132135957479477,'#6ad3ab','下界 41.321 mm'],[1.035,'#6db9f5','上界 1035 mm']]",
        'z=k?.65:.13':'z=.04132135957479477',
        'Math.min(Math.abs(p[2]-.13),Math.abs(p[2]-.65))<=half':'(p[2]>=.04132135957479477&&p[2]<=1.035)',
        'for(const z of[.13,.65])':'for(const z of[])',
        '绿色：该切面自由':'绿色：完整高度已证自由',
        '红色：该切面障碍':'红色：高度区间内有实测终点',
        'task:snapshot.task,route:snapshot.route':'task:snapshot.task,route:snapshot.route,blocker:snapshot.blocker,map:snapshot.map_stats,continuous_transit:snapshot.transit',
    }
    for a,b in sorted(replacements.items(),key=lambda item:-len(item[0])):
        if a not in t:raise ValueError('Report template changed: '+a[:80])
        t=t.replace(a,b)
    t=t.replace(' const box=data.clouds.boxes[k];',""" for(const p of(snapshot.blocker?.missing_xyz||[])){ctx.strokeStyle='#ad55c0';ctx.lineWidth=2;ctx.strokeRect(px(p)-3,py(p)-3,6,6)}
 const box=data.clouds.boxes[k];""")
    t=t.replace(" const c=Math.cos(q[2]),s=Math.sin(q[2]),bodypoint", """ if(!localOnly)for(const p of(snapshot.blocker?.missing_xyz||[])){const v=project(p);ctx.strokeStyle='#ed9bff';ctx.lineWidth=2;ctx.strokeRect(v[0]-3,v[1]-3,6,6)}
 const c=Math.cos(q[2]),s=Math.sin(q[2]),bodypoint""")
    t=t.replace('灰色：未知</span>', '灰色：未知</span><span>紫框：最近一次查询的缺证据位置（查询姿态见详情）</span>')
    return presentation_fixes(t)

def build(root):
    run=root/'run_v1';completion=read(run/'completion_receipt.json');validation=read(run/'validation_final.json')
    datasets=[];receipts=[];manifest=[];comparisons=[]
    baseline=ROOT/'depth_method/outputs/depth_v2_continuous_full36_20261104_v1/run_v1/native'
    for i,audit in enumerate(completion['cases']):
        data,movie,receipt=case_data(run,audit['case'],audit);datasets.append((data,movie));receipts.append(receipt);s=data['summary']
        manifest.append(dict(index=i,name=s['case'],strict=s['strict'],practical=s['practical'],collision=s['contacts'],outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames']))
        old=read(baseline/s['case']/'result.json');os=read(baseline/s['case']/'scoring_eval_only.json')
        comparisons.append(dict(case=s['case'],old=dict(outcome=old['outcome'],strict=os['strict_success'],practical=os['practical_success'],sim_seconds=old['sim_seconds'],collision=bool(old['contacts']) or old['outcome']=='collision'),new=s))
    rows=[]
    for c in comparisons:
        for label,r in [('旧双切面',c['old']),('新完整高度单图',c['new'])]:
            values=[c['case'],label,r['outcome'],'通过' if r['strict'] else '未通过','通过' if r['practical'] else '未通过',f"{r['sim_seconds']:.1f}",int(r.get('collision',r.get('contacts',0)))]
            rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    summary='''<section class="card"><h2>本轮接入与结果</h2><p>RGB-D观测 → 平面SLAM保留三维测量 → 在机体离地41.321～1035毫米内保留全部有效深度终点 → 压缩为一张5厘米二维图 → 完整矩形SE2规划、转向扫掠及全部提前制动 → 连续子目标执行。真实SAM3.1提供语义目标。</p><p>车体XY包络576.004 × 475.105毫米，水平余量4厘米；高度没有向地面扩张。尺寸来自当前仿真USD的非轮胎CAD与实体碰撞体联合包络，不是实体硬件实测。下界以下的地板不投影，顶端以上物体不投影；范围内任一实测障碍均否决。</p><p>绿色要求20个闭合高度子体积都具有有效原始像素视锥自由证据；灰色仍未知。绿色表示空间列无障碍，路径还须让整个矩形轮廓及转向扫掠都落在可用范围。固定起点半径0.50米、20～1150毫米净空及地面支撑由设置端独立复核，证书不随车移动、不写绿图，实测障碍优先。保留最长0.6米子目标、原速度、无倒车和原12厘米评分。独立碰撞评估保留旧20毫米底座代理与实际接触检查，不随新规划包络放宽。</p><p>每例仅一次，120秒仿真总预算；连续转移包含前置找冰箱任务。本轮为已知失败开发集，Isaac同步仿真加真实SAM推理，没有连接实体底盘。完整高度覆盖采用名义几何，不代表深度误差、定位误差或实机实时保证。</p><div style="overflow:auto"><table style="border-spacing:12px;text-align:left"><thead><tr><th>案例</th><th>版本</th><th>终态</th><th>严格</th><th>实用</th><th>仿真秒</th><th>碰撞</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table></div><p>各次轨迹和观测不同；新旧评分原样保留，不把零碰撞等同任务成功。</p><p>工程检查 '''+str(completion['engineering_tests'])+''' 项；源码／原始RGB／SAM来源核验：'''+('通过' if validation['passed'] else '未通过')+'''；全部非零指令及提前制动因果回放：'''+('通过' if completion['all_safety_replays_passed'] else '未通过')+'''。</p></section>'''
    t=template_for_single_map().replace('<section class="card"><div class="toolbar"><label>分组 ',summary+'<section class="card"><div class="toolbar"><label>分组 ')
    note=root/'findings.html'
    if note.exists():t=t.replace(summary,summary+note.read_text())
    before,after=t.split('__PAYLOADS__');output=root/'Full_Height_Navigation_Report.html'
    with output.with_suffix('.partial').open('w') as stream:
        stream.write(before)
        for i,(data,movie) in enumerate(datasets):
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
            stream.write(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            stream.write(f'<script type="application/octet-stream" id="video-{i}">'+movie+'</script>\n')
        stream.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False)))
    output.with_suffix('.partial').replace(output)
    write(root/'comparison.json',comparisons)
    write(root/'embedded_report_receipt.json',dict(output=str(output),sha256=sha(output),bytes=output.stat().st_size,
        cases=manifest,sources=receipts,external_assets_required=False,cloud_sampling_affects_planner=False))
    print(json.dumps(dict(report=str(output),cases=len(datasets),bytes=output.stat().st_size)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);build(p.parse_args().root.resolve())
