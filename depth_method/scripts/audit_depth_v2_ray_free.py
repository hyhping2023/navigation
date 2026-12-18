"""Matched causal RGB-D replay of exact-height free layers; no actuators or GT."""
import argparse
import base64
from dataclasses import replace
import hashlib
import html
import io
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(ROOT/'depth_method/scripts')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.layered_map import LayeredMap
from rgbd_v2.diagnostics import export_layers
from rgbd_v2.system_audit import RecordedGraph
from rgbd_v2.validation import protected_assets,freeze_sources


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def image_uri(export,layer,pose,origin,resolution):
    pixels=np.full((*export[layer+'_free'].shape,3),[145,151,158],np.uint8)
    for name,color in [('free',[44,163,91]),('pending',[172,151,205]),
            ('measurement_uncertainty',[230,160,41]),('occupied',[211,72,66])]:
        if layer+'_'+name in export:pixels[export[layer+'_'+name]]=color
    lo=np.maximum(0,np.floor((pose[:2]-2-origin)/resolution).astype(int))
    hi=np.minimum(pixels.shape[:2],np.ceil((pose[:2]+2-origin)/resolution).astype(int))
    crop=pixels[lo[0]:hi[0],lo[1]:hi[1]]
    picture=Image.fromarray(np.flipud(crop.transpose(1,0,2))).resize((500,500),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(picture)
    def point(xy):
        uv=(xy-origin)/resolution-lo
        return (float(uv[0]/(hi[0]-lo[0])*500),float(500-uv[1]/(hi[1]-lo[1])*500))
    px,py=point(pose[:2]);draw.ellipse((px-4,py-4,px+4,py+4),fill='white')
    draw.line([point(pose[:2]),point(pose[:2]+.3*np.array([np.cos(pose[2]),np.sin(pose[2])]))],fill='white',width=3)
    buffer=io.BytesIO();picture.save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def replay(folder,target,settings,end_sequence):
    target.mkdir()
    config=json.loads((folder/'derived_config.json').read_text())
    # Preserve this recording's actual camera, robot and measurement error.
    config['development']['stage2_navigation']['depth_v2']['ray_free_space']=settings
    write(target/'replay_config.json',config)
    graph=RecordedGraph();g=DepthV2EvidenceMap(config,graph);adapter=NativeAdapter(config)
    x=DepthV2Checker(g,config['development']['stage2_navigation']['depth_v2'])
    rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['tracking']['tracked'] and r['observation_sequence']<=end_sequence]
    if not rows:raise ValueError('No causal tracked source prefix')
    integration=[];inputs={};snapshots=[];begin=perf_counter()
    checkpoints={0,len(rows)//2,len(rows)-1}
    for ordinal,row in enumerate(rows):
        graph.update(row['slam']);seq=int(row['observation_sequence']);stamp=float(row['observation_time_s'])
        rgb=folder/'rgb'/f'{seq:06d}.png';depth=folder/'depth_f32'/f'{seq:06d}.npy'
        for path in [rgb,depth]:inputs[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        raw=NativeFrame(np.asarray(Image.open(rgb).convert('RGB')),np.load(depth),stamp,stamp,stamp,seq)
        pose=np.asarray(row['estimated_pose_se2']);start=perf_counter()
        g.integrate(adapter.aligned_depth_grid(raw),pose);integration.append(perf_counter()-start)
        if not np.isclose(g.pose_budget,row['map']['pose_budget_m'],atol=1e-8):
            raise AssertionError('Original causal pose budget differs')
        if ordinal%20==0:
            print(json.dumps(dict(source=str(folder),processed=ordinal+1,sequence=seq,elapsed_s=perf_counter()-begin)),flush=True)
        if ordinal not in checkpoints:continue
        start=perf_counter();x.sync();build=perf_counter()-start
        baseline=LayeredMap(x.body,incremental_slices=True,eager_heading_masks=False)
        baseline.update(replace(x.layers.snapshot,height_free=None))
        old=export_layers(baseline);new=export_layers(x.layers)
        layers=[]
        for box in x.body.boxes:
            name=box.name;before=old[name+'_free'];after=new[name+'_free']
            assert not (before&~after).any(),'New coverage unexpectedly removed old freedom'
            assert not (after&(new[name+'_occupied']|new[name+'_measurement_uncertainty'])).any()
            layers.append(dict(name=name,height_m=list(x.body.z_bounds(box)),
                previous_green_columns=int(before.sum()),green_columns=int(after.sum()),
                added_green_columns=int((after&~before).sum()),unknown_columns=int(new[name+'_unknown'].sum()),
                measured_columns=int(new[name+'_occupied'].sum()),uncertainty_columns=int(new[name+'_measurement_uncertainty'].sum())))
        snapshots.append(dict(sequence=seq,time_s=stamp,layers=layers,layer_sync_s=build))
    # Query both fields on the same measured map. These timings exclude 3-D
    # fallback and are explicitly component results, not navigation latency.
    rng=np.random.default_rng(20261102)
    poses=np.column_stack((rng.uniform(pose[:2]-1.,pose[:2]+1.,(256,2)),rng.uniform(-np.pi,np.pi,256)))
    component=[];positive=[]
    for label,layers in [('previous',baseline),('ray_free',x.layers)]:
        latencies=[];accepted=[]
        for q in poses:
            start=perf_counter();valid=layers.check_body(q).valid;latencies.append(perf_counter()-start);accepted.append(valid)
        component.append(dict(method=label,queries=len(poses),accepted=int(sum(accepted)),
            p50_ms=float(np.median(latencies)*1000),p95_ms=float(np.percentile(latencies,95)*1000)))
        if label=='ray_free':positive=poses[np.asarray(accepted)]
    latencies=[];accepted=[]
    for q in poses:
        start=perf_counter();query=x.layers.try_certify_body(q);latencies.append(perf_counter()-start)
        accepted.append(query is not None)
    component.append(dict(method='ray_free_positive_probe_only',queries=len(poses),accepted=int(sum(accepted)),
        p50_ms=float(np.median(latencies)*1000),p95_ms=float(np.percentile(latencies,95)*1000),
        negative_result_is_only_cache_miss=True,excludes_3d_fallback=True))
    # Independent original pixel-volume engine verifies sampled free leaves.
    # This does not reuse rectangle minima or the new layer's truth values.
    from rgbd_v2.pixel_volume import convex_volume_pixel_proof
    from rgbd_v2.tile_cover import box_vertices
    checked=0;oracle_failures=[]
    for band in g.ray_free.bands:
        ids=np.argwhere(new[band['name']+'_free'])
        if not len(ids):continue
        for cell in ids[np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int)]:
            for level,(z0,z1) in enumerate(band['bounds']):
                sequences=band['witnesses'][*cell,level]
                entries={int(e[2]):e for e in g.archive}
                low=np.r_[g.origin+cell*g.resolution,z0];high=np.r_[low[:2]+g.resolution,z1]
                vertices=box_vertices(low,high)
                for seq in sequences[sequences>=0]:
                    entry=entries.get(int(seq))
                    if entry is None:continue
                    checked+=1
                    if not convex_volume_pixel_proof(vertices,entry[3],entry[4],g.camera,g.p):
                        oracle_failures.append(dict(layer=band['name'],cell=cell.tolist(),level=level,sequence=int(seq)))
    if oracle_failures:raise AssertionError('Independent free-volume oracle disagreement: '+str(oracle_failures[:3]))
    final=dict(source=str(folder.relative_to(ROOT)),scope='causal_recorded_RGBD_prefix_same_obstacles_and_error',
        processed_frames=len(rows),end_sequence=int(rows[-1]['observation_sequence']),end_time_s=stamp,
        measurement_error={k:g.p[k] for k in ['depth_error_constant_m','depth_error_quadratic_m']},
        snapshots=snapshots,free_index=g.ray_free.stats(),integration_p50_ms=float(np.median(integration)*1000),
        integration_p95_ms=float(np.percentile(integration,95)*1000),component_queries=component,
        independent_original_pixel_volume_checks=checked,independent_oracle_failures=oracle_failures,
        elapsed_wall_s=perf_counter()-begin,GT_used=False,native_executions=0,navigation_success_evaluated=False)
    np.savez_compressed(target/'layers.npz',**new,**{'previous_'+k:v for k,v in old.items()},pose=pose)
    write(target/'inputs_sha256.json',inputs);write(target/'result.json',final)
    pictures=[]
    for box in x.body.boxes:
        pictures.append(dict(name=box.name,before=image_uri(old,box.name,pose,g.origin,g.resolution),
            after=image_uri(new,box.name,pose,g.origin,g.resolution)))
    return final,pictures


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,action='append',required=True)
    parser.add_argument('--end-sequence',type=int,default=181)
    parser.add_argument('--cases',default='door_cold_start_05,workarea_random_cold_start_06')
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    before=protected_assets();write(output/'protected_before.json',before)
    if not before['passed']:raise RuntimeError('Protected asset mismatch')
    frozen=freeze_sources(output)
    relative=Path(__file__).resolve().relative_to(ROOT)
    destination=output/'source_snapshot'/relative;destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(Path(__file__).read_bytes());frozen[str(relative)]=hashlib.sha256(destination.read_bytes()).hexdigest()
    write(output/'source_sha256.json',frozen)
    settings=load_nav3d(ROOT/'depth_method/config/femto_depth_v2_ray_free_original_v1.json')['development']['stage2_navigation']['depth_v2']['ray_free_space']
    all_results=[];cards=[]
    for source in args.source:
        source=source.resolve()
        for name in args.cases.split(','):
            title=source.name+'/'+name
            result,pictures=replay(source/'native'/name,output/(source.name+'_'+name),settings,args.end_sequence)
            all_results.append(result)
            cards.append('<article><h2>'+html.escape(title)+'</h2><pre>'+html.escape(json.dumps(result['snapshots'][-1],ensure_ascii=False,indent=2))+'</pre>'+''.join(
                '<h3>'+p['name']+'</h3><div class="pair"><figure><figcaption>此前：整块粗体素自由投影</figcaption><img src="'+p['before']+'"></figure><figure><figcaption>新增：精确高度自由覆盖</figcaption><img src="'+p['after']+'"></figure></div>' for p in pictures)+'</article>')
            write(output/'summary.json',dict(scope='matched_causal_prefix_component_replay',cases=all_results,
                native_executions=0,navigation_acceptance=False,protected_after=protected_assets()))
            (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>深度射线自由空间优化</title><style>body{font:16px sans-serif;margin:30px;background:#13202c;color:#eef}article{margin:30px 0;padding:20px;background:#203140}.pair{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0}img{width:min(42vw,500px)}pre{white-space:pre-wrap}</style><h1>深度射线自由空间与精确高度切片</h1><p>绿色：对应完整高度有自由证据；红色：实测表面；橙色：误差交集；紫色：待计算；灰色：缺观测。图像为机器人附近4米窗口。原测量条件分别保留。</p><p>本报告仅为旧数据因果前缀回放，新增原生导航0次，未评估完整导航成功。</p>'+''.join(cards))
    print(json.dumps(dict(done=True,cases=len(all_results),output=str(output))),flush=True)


if __name__=='__main__':main()
