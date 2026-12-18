"""Standalone layered evidence report; numerical fixtures and native scopes stay explicit."""
import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path
import subprocess
import numpy as np
import imageio_ffmpeg
from PIL import Image


def read(path):return json.loads(path.read_text())


def maps_from(path):
    with np.load(path,allow_pickle=False) as data:
        names=sorted(k[:-9] for k in data.files if k.endswith('_occupied') and k[:-9]+'_free' in data.files)
        maps=[]
        for index,name in enumerate(names):
            occupied=data[name+'_occupied'];free=data[name+'_free'];pending=data[name+'_pending']
            colors=np.full((*occupied.shape,3),[145,151,158],np.uint8)
            colors[free]=[44,163,91];colors[pending]=[190,175,218];colors[occupied]=[211,72,66]
            origin=data['v2_origin_xyz'][:2];resolution=data['v2_resolution_xyz'][0]
            low=np.maximum(0,np.floor(([-2,-2]-origin)/resolution).astype(int))
            high=np.minimum(occupied.shape,np.ceil(([2,2]-origin)/resolution).astype(int))
            crop=colors[low[0]:high[0],low[1]:high[1]]
            image=Image.fromarray(np.flipud(crop.transpose(1,0,2))).resize((600,600),Image.Resampling.NEAREST)
            buffer=io.BytesIO();image.save(buffer,format='PNG')
            maps.append(dict(name='底座层' if index==0 else '上身层',height=data[name+'_height_m'].tolist(),
                             image='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode(),
                             occupied=int(occupied.sum()),free=int(free.sum()),pending=int(pending.sum())))
        return maps,bool(data['v2_full_padded_height_covered'])


def video(case,target):
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    if not target.exists():
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-framerate','10','-i',
                        str(case/'rgb/%06d.png'),'-c:v','libx264','-preset','fast','-crf','24',
                        '-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
    probe=subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-threads','2','-i',str(target),
                          '-map','0:v:0','-f','null','-','-progress','pipe:1','-nostats'],
                         capture_output=True,text=True,check=True)
    count=int([line.partition('=')[2] for line in probe.stdout.splitlines() if line.startswith('frame=')][-1])
    if count!=len(list((case/'rgb').glob('*.png'))):raise ValueError('Incomplete native video')
    return 'data:video/mp4;base64,'+base64.b64encode(target.read_bytes()).decode(),count


def build(root,native,benchmark_name):
    benchmark=read(root/benchmark_name/'benchmark.json')
    datasets=[]
    for directory in sorted(root.glob('*replay')):
        if not (directory/'layers.npz').exists():continue
        result=read(directory/'causal_replay.json');maps,covered=maps_from(directory/'layers.npz')
        datasets.append(dict(name='完整体素回放' if result.get('full_v2_occupancy') else '原地图扩展高度回放',
            scope=f"旧门口05因果RGB-D，{result['source_frames']}帧；原生执行0",maps=maps,height_covered=covered,
            reason=result['body_query']['reason'],missing=result['body_query']['missing_xyz_count'],
            occupied=result['body_query']['occupied_xyz_count'],source=result['source_coverage'],video=None))
    receipt=read(native/'v2_runtime_audit.json') if native and (native/'v2_runtime_audit.json').exists() else None
    videos=[]
    if native:
        for name in read(native/'experiment.json')['cases']:
            case=native/'native'/name
            if not (case/'result.json').exists():continue
            paths=sorted((case/'maps').glob('*.npz'));maps,covered=maps_from(paths[-1])
            data,frames=video(case,root/(name+'_shadow.mp4'));videos.append(dict(case=name,frames=frames))
            result=read(case/'result.json')
            datasets.append(dict(name='门口05影子接线' if name.startswith('door') else '操作区06影子接线',
                scope='24秒原生影子验证；运动由原控制器决定；不计v2完整导航成绩',
                maps=maps,height_covered=covered,reason=result['outcome'],missing=None,occupied=None,
                source={},video=data))
    payload=json.dumps(datasets,ensure_ascii=False).replace('<',chr(92)+'u003c')
    p95=benchmark['p95_reduction_fraction']*100
    tests=read(native/'experiment.json')['engineering_tests'] if native else None
    summary=(f"{tests}项工程测试；" if tests is not None else '')+f"合成查询P95降低{p95:.1f}%；建图索引成本单列；完整v2导航未验收。"
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>深度 v2 实现与分层证据</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#26313b;background:#f4f6f8;margin:0}main{max-width:1120px;margin:auto;padding:24px}
h1{font-size:28px}select{font:inherit;max-width:100%;padding:8px}section{background:white;border-radius:12px;padding:18px;margin:18px 0}
.maps{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}img{width:100%;height:auto;border:1px solid #ddd}video{width:100%;max-height:500px;background:#111}
.pill{display:inline-block;padding:2px 10px;border-radius:20px;background:#e4ebf1;margin-right:8px}.warning{background:#fff0c9;padding:12px}
table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}.legend{display:flex;flex-wrap:wrap;gap:12px}.legend span{border-left:14px solid;padding-left:6px}
@media(max-width:650px){main{padding:12px}.maps{grid-template-columns:1fr}h1{font-size:24px}}
</style><main><h1>深度 v2 实现与分层证据</h1><p>SUMMARY</p>
<section><p>选择资料查看双层地图与原生影子录像。</p><select id="dataset" aria-label="选择资料"></select><p id="scope"></p><p id="warning" class="warning"></p>
<div class="legend"><span style="border-color:#2ca35b">已证自由</span><span style="border-color:#d34842">占据标签</span><span style="border-color:#beafda">待计算</span><span style="border-color:#91979e">未知</span></div>
<p>各层显示自身完整高度的证据；绿色不单独代表整车可走。占据体素包含测量误差与量化范围，不能直接等同真实实体碰撞。</p>
<div id="maps" class="maps"></div><p id="reason"></p><video id="video" controls preload="metadata"></video></section>
<section><h2>同输入几何查询</h2><p>冻结r49车体检查器与v2交替执行，5次重复、每次160个相同查询。所有v2放行均通过独立多边形裁剪核对；这是一组合成几何基准。</p>
<table><thead><tr><th>指标</th><th>r49</th><th>v2</th></tr></thead><tbody>BENCHMARK</tbody></table>
<p>v2索引构建合计 BUILD 秒；包含构建的总计算 TOTAL 秒。源文件、原始数值和保护资产检查保存在同目录。</p></section>
<section><h2>当前边界</h2><p>XYZ均保留4厘米余量。底座要求检查到离地2厘米，原先验从5厘米开始。下扩地图后仍有低高度未知和占据标签；不能靠删点或裁剪解除停车。</p>
<p>当前原生运行属于影子接线验证。原两例正式v2闭环、6次冻结重复、36任务、实机及墙钟实时性仍按计划逐项验收。</p></section></main>
<script>const datasets=PAYLOAD;const select=document.getElementById('dataset');
datasets.forEach((d,i)=>{const o=document.createElement('option');o.value=i;o.textContent=d.name;select.appendChild(o)});
function show(){const d=datasets[Number(select.value)];if(!d)return;
document.getElementById('scope').textContent=d.scope;
document.getElementById('warning').textContent=d.height_covered?'地图覆盖完整加余量高度；通行仍需逐体积与制动认证。':'当前地图未覆盖完整加余量高度，整车认证不通过。';
document.getElementById('maps').replaceChildren();d.maps.forEach(m=>{const a=document.createElement('div');const p=document.createElement('p');p.textContent=m.name+' '+m.height.map(x=>x.toFixed(3)).join(' 至 ')+' 米';const im=document.createElement('img');im.src=m.image;im.alt=m.name+'占据自由与未知分布';a.append(p,im);document.getElementById('maps').appendChild(a)});
document.getElementById('reason').textContent='状态：'+d.reason+(d.missing===null?'':'；缺证据样本 '+d.missing+'，占据标签 '+d.occupied);
const v=document.getElementById('video');v.pause();v.hidden=!d.video;if(d.video)v.src=d.video;else v.removeAttribute('src');}
select.onchange=show;show();window.reportData=datasets;</script></html>'''
    rows=[]
    for key,title in [('p50_ms','P50 毫秒'),('p95_ms','P95 毫秒'),('p99_ms','P99 毫秒'),('sum_s','查询合计 秒')]:
        rows.append(f'<tr><td>{title}</td><td>{benchmark["legacy"][key]:.4f}</td><td>{benchmark["layered"][key]:.4f}</td></tr>')
    page=page.replace('SUMMARY',html.escape(summary)).replace('BENCHMARK',''.join(rows))
    page=page.replace('BUILD',f'{benchmark["layered_index_build"]["sum_s"]:.4f}').replace('TOTAL',f'{benchmark["layered_total_including_build_s"]:.4f}').replace('PAYLOAD',payload)
    path=root/'Depth_V2_Implementation_Report.html';path.write_text(page)
    result=dict(report=str(path),datasets=len(datasets),videos=videos,standalone=True,
        scope='engineering_and_shadow_report_not_navigation_acceptance',native_runtime_audit=receipt,
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'report_inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--native',type=Path)
    p.add_argument('--benchmark',default='benchmark_frozen_r49')
    a=p.parse_args();result=build(a.root.resolve(),None if a.native is None else a.native.resolve(),a.benchmark)
    print(json.dumps({k:v for k,v in result.items() if k!='native_runtime_audit'},ensure_ascii=False))


if __name__=='__main__':main()
