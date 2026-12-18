"""Standalone experimental report with original video, SAM and slice contours."""
import argparse
import base64
import gzip
import hashlib
import html
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(ROOT/'depth_method/scripts')]
from report_depth_v2_native import build as native_report
from build_depth_v2_full36_embedded import measured_clouds,presentation_clock,sha
from experiment_depth_v2_surface_slices import filtered_depth,SOURCE
from rgbd_v2.plane_navigation import TwoPlaneMap


def read(path):return json.loads(path.read_text())
def image_uri(array):
    stream=io.BytesIO();Image.fromarray(array).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()


def component_data(root):
    result=read(root/'components_v2/components.json');data=[]
    for path in sorted((root/'components_v2').glob('*.npz')):
        case,seq=path.stem.rsplit('_',1);seq=int(seq)
        sample=next(x for x in result['samples'] if x['case']==case and x['sequence']==seq)
        z=np.load(path);occupied=z['baseline_occupied'];free=z['baseline_free'];new=z['contours_occupied']
        seen=(free|new).any(axis=2);ii,jj=np.nonzero(seen)
        lo=np.maximum([ii.min()-4,jj.min()-4],0);hi=np.minimum([ii.max()+5,jj.max()+5],seen.shape)
        layers=[]
        for k in range(2):
            before=np.where(occupied[:,:,k],2,np.where(free[:,:,k],1,0))
            after=np.where(new[:,:,k]&~occupied[:,:,k],3,before)
            colors=np.array([[222,227,233],[106,211,171],[229,91,91],[151,80,212]],np.uint8)
            layers.append([image_uri(colors[a[lo[0]:hi[0],lo[1]:hi[1]]].transpose(1,0,2)[::-1]) for a in [before,after]])
        with Image.open(SOURCE/case/'rgb'/f'{seq:06d}.png') as im:
            im.thumbnail((640,360));stream=io.BytesIO();im.save(stream,format='JPEG',quality=80)
        data.append(dict(label=case+' · '+str(sample['time_s'])+' s',layers=layers,stats=sample,
            rgb='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()))
    return data


def findings(root):
    components=read(root/'components_v2/components.json')
    first=read(root/'components_v1/components.json')
    synthetic=read(root/'synthetic_v2/synthetic.json')
    replays=[read(p) for p in sorted(root.glob('replay_*_v2/*_replay.json'))]
    labels=dict(baseline='旧版离散交点',equivalent='共享筛选／等价点图',contours='连续切线候选')
    rows=[]
    for key,value in components['timings'].items():
        rows.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in [labels[key],f"{value['p50_ms']:.2f}",f"{value['p95_ms']:.2f}",f"{value['sum_s']:.3f}"])+'</tr>')
    replay_rows=[]
    for replay in replays:
        for key,value in replay['timings'].items():
            replay_rows.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in [replay['case'],replay['frames'],labels[key],f"{value['p50_ms']:.2f}",f"{value['p95_ms']:.2f}",f"{value['maximum_ms']:.1f}",f"{value['sum_s']:.2f}"])+'</tr>')
    added=sum(sum(s['added_occupied_cells']) for s in components['samples'])
    prior_free=sum(sum(s['added_over_prior_free']) for s in components['samples'])
    count=sum(r['frames'] for r in replays)
    collision_review=read(root/'old_collision_source_review.json')
    old_samples=sum(len(c['samples']) for c in collision_review['cases'])
    collision_added=sum(sum(s['added_occupied']) for c in collision_review['cases'] for s in c['samples'])
    completion=read(root/'run_v1/completion_receipt.json');native_rows=[]
    terminal=read(root/'terminal_query_review.json')
    terminal_note=(f'<p>门口末帧目标仍为当前观测确认，估计停靠位还差 {terminal["estimated_goal_distance_m"]*100:.2f} cm、'
        f'朝向还差 {np.degrees(terminal["estimated_goal_yaw_error_rad"]):.2f}°。对同一批新观测做事后查询，'
        '旧点图和新切线图的当前位置与停靠位都通过，两者都能给出包含终点转向的完整几何连接。'
        '因此不能把这一帧的失败解释为新增切线堵死路径。</p>'
        f'<p>本次门口阶段二接收端纯转向指令累计 {terminal["stage2_receiver_turn_only_s"]:.1f} s，'
        f'其中角速度不超过 0.08 rad/s 的小转向占 {terminal["stage2_receiver_small_turn_s"]:.1f} s；'
        f'前进指令累计 {terminal["stage2_receiver_forward_s"]:.1f} s。下一步应优先检查路线续接、小角度停车和末端朝向交接。'
        '这是指令时长与末帧几何反事实，不等于已复现在线全部决策约束；没有重执行、延长预算或改写超时评分。</p>')
    for item in completion['cases']:
        folder=root/'run_v1/native'/item['case'];result=read(folder/'result.json')
        decisions=[json.loads(line) for line in (folder/'decisions.jsonl').open()]
        stage3=next((r['observation_time_s'] for r in decisions if r['stage']==3),None)
        mapping=[r['computation_timings_s']['mapping_s'] for r in decisions if 'mapping_s' in r['computation_timings_s']]
        total=[r['computation_timings_s']['total_s'] for r in decisions]
        native_rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [item['case'],item['outcome'],
            '通过' if item['strict'] else '未通过','通过' if item['practical'] else '未通过',
            '未进入' if stage3 is None else f'{stage3:.1f} s',f"{result['sim_seconds']:.1f} s",
            f'{np.percentile(mapping,95)*1000:.1f}',f'{np.percentile(total,95)*1000:.1f}',item['collisions']])+'</tr>')
    table=lambda headings,body:'<div style="overflow:auto"><table style="width:100%;text-align:left;border-spacing:10px"><thead><tr>'+''.join('<th>'+h+'</th>' for h in headings)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
    return (f'<section class="card"><h2>成型方案：全像素筛选 → 局部表面切线 → 两层地图</h2>'
        '<p>保留 512×512 原始深度，先计算终点高度，再共享两层的相邻像素有效性、深度差和空间距离筛选。'
        '只给跨越 130／650 mm 的像素邻域建立局部三角形，求精确高度交线，并标记线段经过的全部 2.5 cm 栅格。'
        '交线属于由实测邻域支持的插值几何，不冒充新增实测端点；高度带为 0，地板不抬高。</p>'
        '<p>原始障碍交点全部保留；相邻深度差 2 cm、空间边长 4 cm 的限制保持。无效像素与深度断层不连接。'
        '自由证据仍采用原始像素射线交点，未知不放行，本轮没有用填洞扩大绿色。'
        'SLAM 修正时保留逐源写图，把过期判定和统计扫描延后到历史重放结束。</p>'
        '<details><summary>运行结构、缓存与复现入口</summary>'
        '<p>原始深度 → 一次有效性／高度筛选 → 两层共享邻接条件 → 跨层候选三角形 → 连续交线栅格化 → '
        '原双层车体与路线认证 → 轮速执行。SAM、目标关联、控制参数、4 cm 水平余量和末端评分不改。</p>'
        '<p>固定相机射线与射线穿面位置预计算；不可变观测的自由掩码、障碍点和切线结果采用 128 MiB 缓存。'
        '原始深度仍按 0.1 秒来源间隔、120 秒时效、最多 1201 帧保留，原始数组最多约 1.17 GiB；'
        '128 MiB 不是整个进程内存上限。回环后按当前来源位姿重建，旧几何清空；历史证据不刷新成当前观测。</p>'
        '<p>入口：depth_method/scripts/run_depth_v2_surface_slices.py；显式配置：'
        'depth_method/config/femto_depth_v2_surface_contours_v1.json。prepare 使用新输出目录，'
        '通过完整工程检查后冻结源码；native 使用该冻结目录；audit 重放全部非零指令与提前制动。</p>'
        '<p>固定安装角度、平面 SLAM 与同步执行是本轮运行条件；重放中间状态不向规划器提供。'
        '当前没有实体相机／底盘连接，异步共享地图及俯仰横滚变化未验收。</p></details>'
        f'<p>12 张旧观测、每种算法各 3 次交替顺序测量：新增障碍格累计 {added} 个，其中 {prior_free} 个原先为绿格。'
        '这是各帧格子数量之和，含重复物体，不能当作独立障碍数或准确率。</p>'
        '<h2>同输入单帧建图组件</h2>'+table(['算法','中位 ms','P95 ms','36 次累计 s'],rows)+
        f"<p>第一版连续切线中位 {first['timings']['contours']['p50_ms']:.2f} ms；只对跨层像素邻域精算后降为 "
        f"{components['timings']['contours']['p50_ms']:.2f} ms。两个修订的抽样地图与新增格数量一致。P95 未必更快，不宣称稳定提速。</p>"
        f'<h2>完整旧时间线因果回放 · {count} 帧</h2>'+table(['用例','帧','算法','中位 ms','P95 ms','最大 ms','累计 s'],replay_rows)+
        '<p>每帧只使用当时记录的 SLAM 图；等价点图与旧版逐格一致，连续切线保留旧障碍及原自由射线证据。'
        '历史图重建仍可能出现秒级延迟，未达到实机实时控制要求。回放没有新增导航执行或成功率。</p>'
        f'<p>{len(synthetic["cases"])} 组解析几何检查覆盖地板、近远墙、细柱、低障碍、切面上方物体、门缝和遮挡边界，'
        '分别使用对齐与旋转栅格；没有把解析障碍范围外的格子误标为障碍。只有仿真名义几何，不能外推为实机传感器准确率。</p>'
        f'<p>另抽查旧全量中 12 个碰撞案例的 {old_samples} 张碰撞前深度图，新增障碍格累计 {collision_added} 个，'
        '原障碍及自由射线证据均保留。这只是单帧组件复核，没有重跑这 12 例，也没有证明能够避免原碰撞。'
        '本轮新原生仅限下方两个旧起点，各一次、120 秒预算；旧全量结果和原严格评分不改。</p>'
        '<h2>新原生执行结果</h2>'+table(['用例','终态','严格','实用','阶段三','结束仿真时刻','建图 P95 ms','整帧 P95 ms','碰撞事件'],native_rows)+
        terminal_note+
        f'<p>{completion["engineering_tests"]} 项工程检查；运动指令及全部提前制动核验：'
        +('通过' if completion['all_safety_replays_passed'] else '未通过')+
        '。该核验仅覆盖两名义切面，不代表完整高度。原生推理暂停物理；墙钟耗时和实机实时性分开解释。</p></section>'
        '<section class="card"><h2>同一观测：旧图与连续切线对照</h2><div class="toolbar"><select id="comparisonCase"></select>'
        '<select id="comparisonLayer"><option value="0">底座 130 mm</option><option value="1">上身 650 mm</option></select></div>'
        '<div class="split"><div><h3>原始 RGB</h3><img id="comparisonRGB" style="width:100%"></div>'
        '<div><p id="comparisonStats"></p><p>红：原有障碍；紫：新增连续切线覆盖；绿：原自由；灰：未知。两张地图保持同一裁切和比例。</p></div></div>'
        '<div class="split"><div><h3>旧图</h3><img id="comparisonOld" style="width:100%;image-rendering:pixelated"></div>'
        '<div><h3>新图（紫色标新增）</h3><img id="comparisonNew" style="width:100%;image-rendering:pixelated"></div></div></section>')


def presentation_fixes(template):
    """Keep immediate timeline seeks pending until video metadata is ready."""
    replacements={
        'now=0,loading=false;':'now=0,loading=false,pendingVideoSeek=null;',
        'active=index;loading=true;':'active=index;loading=true;pendingVideoSeek=null;now=0;',
        "function seek(t){$('time').value=t;setTime(t);if($('video').readyState>=1)$('video').currentTime=Math.min(t,$('video').duration||t)}":
        """function applyVideoSeek(){const v=$('video');if(pendingVideoSeek===null||v.readyState<1)return;const target=Math.min(pendingVideoSeek,v.duration||pendingVideoSeek);if(Math.abs(v.currentTime-target)<1e-6){pendingVideoSeek=null;return}v.currentTime=target}
$('video').onloadedmetadata=()=>{if($('video').currentSrc===videoURL)applyVideoSeek()};
$('video').onseeked=()=>{const v=$('video');if(pendingVideoSeek!==null&&Math.abs(v.currentTime-pendingVideoSeek)<.02){pendingVideoSeek=null;$('time').value=v.currentTime;setTime(v.currentTime)}else applyVideoSeek()};
function seek(t){$('time').value=t;setTime(t);pendingVideoSeek=now;applyVideoSeek()}""",
        "$('video').ontimeupdate=()=>{if(!loading){":"$('video').ontimeupdate=()=>{if(!loading&&pendingVideoSeek===null){",
    }
    for old,new in replacements.items():
        if template.count(old)!=1:raise ValueError('Presentation template changed: '+old[:50])
        template=template.replace(old,new,1)
    return template.replace('width:100%;image-rendering:pixelated',
        'width:100%;height:480px;object-fit:contain;background:#edf1f4;image-rendering:pixelated')


def build(root):
    native_report(root)
    original=(root/'Two_Plane_SAM3_Native_Report.html').read_text()
    cases,_=json.JSONDecoder().raw_decode(original.split('<script>const DATA=',1)[1])
    if any('error' in c for c in cases):raise ValueError('Preserve infrastructure failures separately before report finalization')
    template=(ROOT/'depth_method/report_assets/full36_embedded.html').read_text()
    template=template.replace('深度 V2 · 36 例视频与切片点云','深度 V2 · 连续切线建图实验')
    template=template.replace('36 例导航 · 视频与双高度切片点云','连续切线建图 · 方案、实验与原生导航')
    template=template.replace('DEPTH V2 / ORIGINAL 36 CASES / OFFLINE REVIEW','DEPTH V2 / SURFACE CONTOURS / RECORDED EVIDENCE')
    template=template.replace('独立候选 rgbd-v2-two-plane-native-dev-v6','独立候选 rgbd-v2-surface-contours-dev-v1')
    template=template.replace('Isaac 仿真数据 · 无新增导航执行。','Isaac 仿真数据 · 展示本轮新原生执行，报告导出本身不增加执行次数。')
    template=template.replace('<option value="door_cold_start">门口 · 12 例</option><option value="station_transfer_continuous_session">连续转移 · 12 例</option><option value="desk_random_cold_start">课桌 · 6 例</option><option value="workarea_random_cold_start">操作区 · 6 例</option>',
        '<option value="door_cold_start">门口旧起点</option><option value="workarea_random_cold_start">操作区旧起点</option>')
    template=template.replace('<section class="card"><div class="toolbar"><label>分组 ',findings(root)+'<section class="card"><div class="toolbar"><label>分组 ')
    template=template.replace('<label><input id="rays"', '<label><input id="surfaceCuts" type="checkbox" checked>点云来源帧的障碍切线</label><label><input id="rays"')
    overlay="""if($('surfaceCuts').checked&&latestCloud?.cuts){const g=data.clouds.graphs[String(snapshot.sequence)],p=sourcePose(latestCloud,g),c=Math.cos(p[2]),s=Math.sin(p[2]);latestCloud.cuts.forEach((layer,k)=>{const z=k?.65:.13;for(const seg of layer)path(seg.map(q=>[p[0]+c*q[0]-s*q[1],p[1]+s*q[0]+c*q[1],z]),k?'#ffb1e8':'#ffe17a',2)})}
 """
    template=template.replace("const c=Math.cos(q[2]),s=Math.sin(q[2]),bodypoint",overlay+"const c=Math.cos(q[2]),s=Math.sin(q[2]),bodypoint")
    template=template.replace("['cloudMode','planes','planeMap','rays','heightColor']","['cloudMode','planes','planeMap','rays','heightColor','surfaceCuts']")
    template=template.replace('以上均仅影响显示。','以上均仅影响显示。黄色／粉色短线来自下方标注的点云来源帧，是两层上的表面交线，不是新增测量点或全部历史切线。')
    comparisons=component_data(root)
    extra="""<script>const COMPARISONS=__COMPARISONS__;const cc=document.getElementById('comparisonCase'),cl=document.getElementById('comparisonLayer');COMPARISONS.forEach((d,i)=>{const o=document.createElement('option');o.value=i;o.textContent=d.label;cc.append(o)});function compare(){const d=COMPARISONS[+cc.value],k=+cl.value;document.getElementById('comparisonRGB').src=d.rgb;document.getElementById('comparisonOld').src=d.layers[k][0];document.getElementById('comparisonNew').src=d.layers[k][1];document.getElementById('comparisonStats').textContent='本层原障碍 '+d.stats.occupied_cells[k]+' 格，新增 '+d.stats.added_occupied_cells[k]+' 格，其中原绿色 '+d.stats.added_over_prior_free[k]+' 格。';}cc.onchange=cl.onchange=compare;compare();window.__sliceComparison={data:COMPARISONS,compare};</script>""".replace('__COMPARISONS__',json.dumps(comparisons,separators=(',',':'),ensure_ascii=False))
    template=template.replace('</body>',extra+'</body>')
    template=presentation_fixes(template)
    before,after=template.split('__PAYLOADS__');manifest=[];receipts=[];output=root/'Surface_Slices_Report.html'
    with output.with_suffix('.partial').open('w') as stream:
        stream.write(before)
        for i,data in enumerate(cases):
            s=data['summary'];folder=root/s['run']/'native'/s['case'];video=data.pop('video').split(',',1)[1]
            clouds,receipt=measured_clouds(folder,data['snapshots']);c=read(folder/'derived_config.json');grid=TwoPlaneMap(c)
            for frame in clouds['frames']:
                depth=filtered_depth(folder/'depth_f32'/f"{frame['sequence']:06d}.npy",c)
                depth[~np.isfinite(depth)|(depth<c['camera']['depth_min_m'])|(depth>c['camera']['depth_max_m'])]=0
                grid._local_intersections(depth,frame['sequence'],frame['time_s'])
                frame['cuts']=[np.round(v,4).tolist() for v in grid._surface_last_segments]
            data['clouds']=clouds;s['final_scoring_eval_only']=read(folder/'scoring_eval_only.json')
            data=presentation_clock(data,folder)
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
            stream.write(f'<script type="application/octet-stream" id="payload-{i}">'+base64.b64encode(packed).decode()+'</script>\n')
            stream.write(f'<script type="application/octet-stream" id="video-{i}">'+video+'</script>\n')
            manifest.append(dict(index=i,name=s['case'],strict=s['strict'],practical=s['practical'],collision=s['contacts'],outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames']))
            receipts.append(dict(case=s['case'],video_sha256=hashlib.sha256(base64.b64decode(video)).hexdigest(),**receipt))
        stream.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False)))
    output.with_suffix('.partial').replace(output)
    receipt=dict(output=str(output),sha256=sha(output),bytes=output.stat().st_size,cases=manifest,sources=receipts,
        cloud_sampling_affects_planner=False,contours_are_interpolated_geometry=True,external_assets_required=False)
    (root/'embedded_report_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),cases=len(cases),bytes=output.stat().st_size)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);build(p.parse_args().root.resolve())
