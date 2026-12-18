"""Standalone actual-system report; capture, policy and control counts stay distinct."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_depth_v2 import maps_from,video


def read(path):return json.loads(Path(path).read_text())


def build(round_dir):
    audit=read(round_dir/'system_audit.json');datasets=[];videos=[]
    for item in audit['cases']:
        folder=round_dir/'native'/item['case']
        if not (folder/'result.json').exists():continue
        result=read(folder/'result.json');decisions=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()];paths=sorted((folder/'maps').glob('*.npz'))
        maps,covered=maps_from(paths[-1]) if paths else ([],False)
        map_time=None;blocker=None
        if paths:
            with np.load(paths[-1],allow_pickle=False) as data:
                map_time=float(data['time_s'])
                if 'v2_current_required_volume_json' in data:blocker=json.loads(str(data['v2_current_required_volume_json']))
        data,count=video(folder,round_dir/(item['case']+'.mp4'))
        datasets.append(dict(name=item['case'],outcome=result['outcome'],maps=maps,height_covered=covered,
            map_time_s=map_time,source_frames=count,processed_frames=item['processed_frames'],
            capture_age_p50_ms=None if not decisions else float(np.median([r['system_capture_age_s'] for r in decisions])*1000),
            source_clock_audit=item['source_clock_and_artifact_audit_passed'],score=item['score'],
            nonzero_control_ticks=item['nonzero_control_ticks'],control=item['control'],blocker=blocker,video=data))
        videos.append(dict(case=item['case'],frames=count,source='all_captured_RGB_in_simulation_time_10Hz',complete=True))
    strict=sum(c.get('score',{}).get('strict_success',False) for c in audit['cases'])
    summary=f"完整系统原生执行 {len(datasets)} 例；严格通过 {strict}/{len(datasets)}；六次冻结重复与36例尚未启动。"
    payload=json.dumps(datasets,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>深度 v2 完整导航系统验证</title>
<style>body{font:16px/1.6 system-ui;margin:0;background:#f3f5f7;color:#253446}main{max-width:1120px;margin:auto;padding:24px}section{padding:18px;margin:16px 0;background:white;border-radius:12px}select{font:inherit;padding:8px;max-width:100%}video{width:100%;max-height:520px;background:#111}.maps{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}.note{padding:12px;background:#fff0ca}.legend{display:flex;flex-wrap:wrap;gap:12px}.legend span{border-left:12px solid;padding-left:6px}@media(max-width:650px){main{padding:12px}.maps{grid-template-columns:1fr}h1{font-size:25px}}</style>
<main><h1>深度 v2 完整导航系统验证</h1><p>SUMMARY</p><p>相机采集、独立RGB-D导航工作进程、异步SAM语义、前向SE(2)规划及原生执行已接通。推理期间物理继续推进；指令期限从真实采集时刻计算。</p>
<section><select id="case" aria-label="选择案例"></select><p id="status" class="note"></p><video id="video" controls preload="metadata"></video><p>录像保留全部捕获帧，以仿真时间10帧/秒展示。墙钟速度受渲染、存储和计算影响，不能据此认定实时性能。</p><p id="counts"></p></section>
<section><h2>完整高度层与最后阻塞</h2><div class="legend"><span style="border-color:#2ca35b">已证自由</span><span style="border-color:#d34842">占据包络</span><span style="border-color:#91979e">未知</span><span style="border-color:#beafda">待计算</span></div><p>两层共同约束同一位姿。地面附近返回、先验与未知空间不会自动涂成整车可走。地图时间取实际处理帧。</p><p id="maptime"></p><p id="proofcounts" class="note"></p><div id="heightdiagram"></div><div id="maps" class="maps"></div><details><summary>查看完整阻塞与来源记录</summary><pre id="blocker"></pre></details></section>
<section><h2>执行与验收</h2><pre id="control"></pre><p>零运动时的来源与时钟审计通过，不能替代非零完整车体与全部制动认证。原两例严格、来源、制动及视频均通过后，才进入6次冻结重复，再原36例。</p><p><a href="system_audit.json">机器审计回执</a> · <a href="experiment.json">冻结条件</a></p></section></main>
<script>const datasets=PAYLOAD;const choice=document.getElementById('case');datasets.forEach((d,i)=>{let o=document.createElement('option');o.value=i;o.textContent=d.name;choice.append(o)});
function show(){const d=datasets[Number(choice.value)];if(!d)return;document.getElementById('status').textContent='结果：'+d.outcome+'；严格通过：'+Boolean(d.score.strict_success)+'；来源与时钟审计：'+d.source_clock_audit;
document.getElementById('counts').textContent='捕获 '+d.source_frames+' 帧，处理 '+d.processed_frames+' 帧，非零执行 '+d.nonzero_control_ticks+' 个控制周期；采集至决策中位耗时 '+Math.round(d.capture_age_p50_ms)+' 毫秒，原指令期限200毫秒。';
document.getElementById('maptime').textContent='地图来源仿真时间：'+d.map_time_s+' 秒。';const maps=document.getElementById('maps');maps.replaceChildren();d.maps.forEach(m=>{const div=document.createElement('div');const p=document.createElement('p');p.textContent=m.name+' '+m.height.map(x=>x.toFixed(3)).join(' 至 ')+' 米';const im=document.createElement('img');im.src=m.image;im.alt=m.name;div.append(p,im);maps.append(div)});
const b=d.blocker||{},counts=b.refinement_counts||{},first=b.first_blocker;
document.getElementById('proofcounts').textContent='最后体积查询：误差包络冲突 '+(counts.uncertainty_overlap??'未知')+' 块，缺自由证明 '+(counts.unobserved??'未知')+' 块，待计算 '+(counts.pending??'未知')+' 块。误差包络冲突不直接等于实体碰撞。';
const chart=document.getElementById('heightdiagram');chart.replaceChildren();
if(first&&first.occupied_envelope){const req=first.required_z_m.map(x=>x*1000),env=[first.occupied_envelope.low[2]*1000,first.occupied_envelope.high[2]*1000];const low=Math.min(0,...req,...env),high=Math.max(...req,...env)+5,x=z=>170+(z-low)/(high-low)*400;
let svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 620 130');svg.setAttribute('role','img');svg.setAttribute('aria-label','底座检查体积与近地误差包络的高度区间');
svg.innerHTML='<text x="8" y="23" font-size="16">首个阻塞体积的高度区间</text><text x="8" y="58">必须检查的体积</text><text x="8" y="98">返回误差包络</text>'+[[req,43,'#546ec4'],[env,83,'#cf6155']].map(([r,y,c])=>'<rect x="'+x(r[0])+'" y="'+y+'" width="'+(x(r[1])-x(r[0]))+'" height="21" fill="'+c+'"/><text x="'+x(r[0])+'" y="'+(y+36)+'" font-size="12">'+r.map(z=>z.toFixed(1)).join(' 至 ')+' mm</text>').join('');chart.append(svg);}
document.getElementById('blocker').textContent=JSON.stringify(d.blocker,null,2);document.getElementById('control').textContent=JSON.stringify(d.control,null,2);let v=document.getElementById('video');v.pause();v.src=d.video;}
choice.onchange=show;show();window.reportData=datasets;</script></html>'''
    page=page.replace('SUMMARY',html.escape(summary)).replace('PAYLOAD',payload)
    path=round_dir/'Depth_V2_System_Report.html';path.write_text(page)
    receipt=dict(report=str(path),videos=videos,standalone=True,strict_successes=strict,
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        navigation_accepted=audit['navigation_acceptance'])
    (round_dir/'report_inventory.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    return receipt

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True)
    print(json.dumps(build(parser.parse_args().round.resolve()),ensure_ascii=False))
