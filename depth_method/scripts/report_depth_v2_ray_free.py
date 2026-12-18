"""Standalone complete videos and final maps for the independent ray-free trial."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method/scripts'),str(ROOT/'depth_method'),str(ROOT/'our_method')]
from report_depth_v2 import video
from report_depth_v2_slice_navigation import layered_maps
from rgbd_v2.validation import protected_assets


def read(path):return json.loads(path.read_text())
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();native=root/'native_original_v1'
    experiment=read(native/'experiment.json');cases=[];cards=[];videos=[]
    replay=read(root/'causal_replay_v2/summary.json')
    for name in experiment['cases']:
        folder=native/'native'/name
        result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        brake=read(root/(name+'_brake_audit.json'))
        rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
        maps,detail=layered_maps(sorted((folder/'maps').glob('*.npz'))[-1],read(folder/'derived_config.json'))
        with tempfile.TemporaryDirectory(prefix='depth-ray-free-video-') as temporary:
            path=Path(temporary)/'complete.mp4';uri,count=video(folder,path)
            videos.append(dict(case=name,frames=count,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                embedded_complete_video=True,duplicate_export_retained=False))
        timings={}
        for key in ['mapping_s','planning_and_control_s','total_s']:
            values=[r['computation_timings_s'][key] for r in rows if key in r.get('computation_timings_s',{})]
            if values:timings[key]=dict(p50_ms=float(np.median(values)*1000),p95_ms=float(np.percentile(values,95)*1000))
        summary=dict(case=name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
            sim_s=result['sim_seconds'],wall_s=result['wall_seconds'],contacts=len(result['contacts']),
            stage2_entered=any(r['stage']>=2 for r in rows),stage3_entered=any(r['stage']>=3 for r in rows),
            captured_frames=count,requested_nonzero=sum(any(r['command_vw']) for r in rows),
            maximum_center_distance_m=result['max_native_center_drift_m'],panorama_handover_s=result.get('panorama_handover_s'),
            semantic_calls=result.get('semantic_calls'),processing=timings,brake_replay=brake,
            final_checker_stats=rows[-1].get('depth_v2'),final_slice_index=detail.get('slice_index'),
            final_ray_free_index=rows[-1].get('map',{}).get('v2_ray_free_space'),
            final_maps=[{k:v for k,v in m.items() if k!='image'} for m in maps],
            last_diagnosis=detail['diagnosis'])
        cases.append(summary)
        cards.append('<section><h2>'+html.escape(name)+'</h2><p>'+html.escape(result['outcome'])+
            '；严格 '+str(bool(score['strict_success']))+'；实用 '+str(bool(score['practical_success']))+
            '；碰撞 '+str(len(result['contacts']))+'</p><video controls preload="metadata" src="'+uri+'"></video><div class="maps">'+''.join(
                '<figure><figcaption>'+m['name']+'，自由列 '+str(m['qualified_free_columns'])+'</figcaption><img src="'+m['image']+'"></figure>' for m in maps)+
            '</div><details><summary>完整数值与末次体积诊断</summary><pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></details></section>')
    table=[]
    for c in replay['cases']:
        layers=c['snapshots'][-1]['layers']
        table.append('<tr><td>'+html.escape(c['source'])+'</td>'+''.join('<td>'+str(l['previous_green_columns'])+' → '+str(l['green_columns'])+'</td>' for l in layers)+'<td>'+str(c['independent_original_pixel_volume_checks'])+'</td></tr>')
    conclusion='<section><h2>闭环结论：完整导航未通过</h2><p>严格／实用均0/2，碰撞0；两例均进入阶段二，未进入阶段三。最大离起点分别5.7厘米、10.1厘米。</p><ul><li>底座20～50毫米的误差交集与自由覆盖缺口仍阻断前进。</li><li>两例精细占据索引均触及512 MiB估算容量并保守回退。</li><li>规划与控制计算P95分别14.50秒、9.61秒，端到端提速未通过；本轮整车分层快速认证命中均为0。</li></ul><p>下一步优先处理占据索引的有界压缩／原深度局部回查、阻塞见证快速复用，以及近地多视证据的一致性。原始测量误差及真实障碍否决仍需保留。</p></section>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>深度射线自由空间优化报告</title><style>body{font:16px/1.7 system-ui;background:#f2f5f8;color:#243444;margin:0}main{max-width:1200px;margin:auto;padding:24px}section{background:white;padding:20px;margin:20px 0;border-radius:12px}.maps{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;flex:1;min-width:280px}img{width:100%}video{width:100%;max-height:650px;background:#111}pre{white-space:pre-wrap;overflow-wrap:anywhere}td,th{padding:10px;border-bottom:1px solid #ccd;text-align:left;overflow-wrap:anywhere}table{width:100%;border-collapse:collapse}.note{background:#fff0c9;padding:14px}</style><main><h1>深度射线自由空间与精确双层切片</h1><p>851项工程检查，独立原误差闭环两例；单台固定RGB-D、20毫米名义底座下沿、原固定起点证书。</p><p class="note">本轮功能验证在同步推理时暂停物理，不能作为实机实时性成绩。原15毫米＋深度平方误差保持。绿色表示对应层完整高度的自由证据，白色标记与虚线起点证书另列；灰色缺证据、紫色待计算、橙色测量误差、红色实测表面。</p><section><h2>旧数据因果回放：相同占据图上的自由切片对照</h2><p>四组旧记录各前182帧；原误差与理想RTX分别保留。理想RTX不是Femto实机标定。下表是地图组件变化，不是新增导航成功率。</p><table><tr><th>原记录</th><th>底座绿列</th><th>上身绿列</th><th>独立像素体积核查</th></tr>TABLE</table></section>CARDS</main></html>'''.replace('TABLE',''.join(table)).replace('CARDS',''.join(cards))
    page=page.replace('<section><h2>旧数据因果回放',conclusion+'<section><h2>旧数据因果回放',1)
    report=root/'Depth_V2_Ray_Free_Report.html';report.write_text(page)
    summary=dict(revision='rgbd-v2-ray-free-dev-v1',engineering_tests=experiment['engineering_tests'],
        frozen_runtime_files=experiment['source_files'],native_executions=len(cases),cases=cases,
        strict_successes=sum(c['strict'] for c in cases),practical_successes=sum(c['practical'] for c in cases),
        collisions=sum(c['contacts'] for c in cases),videos=videos,protected_assets=protected_assets(),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),hardware_realtime_accepted=False,
        six_repeats_started=False,original36_started=False)
    write(root/'delivery_summary.json',summary)
    print(json.dumps(dict(report=str(report),strict=summary['strict_successes'],cases=len(cases))),flush=True)


if __name__=='__main__':main()
