"""Standalone exact-height slice viewer for the frozen causal replay."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def binary(a,dtype,compress=False):
    raw=np.ascontiguousarray(a,dtype=dtype).tobytes()
    return base64.b64encode(gzip.compress(raw,mtime=0) if compress else raw).decode()
def png(a):
    buffer=io.BytesIO();Image.fromarray(a).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def build(source,output):
    output.mkdir(parents=True,exist_ok=False);audit=json.loads((source/'audit.json').read_text())
    inputs={str((source/'audit.json').relative_to(ROOT)):sha(source/'audit.json')};cases=[]
    for case in audit['cases']:
        cfg=json.loads((source/case['case']/'replay_config.json').read_text());snapshots=[]
        for entry in case['snapshots']:
            file=source/entry['file'];inputs[str(file.relative_to(ROOT))]=sha(file)
            with np.load(file,allow_pickle=False) as m:
                xy=m['slice_xy'];z=m['slice_z'];layers=[]
                names=sorted(key[:-9] for key in m.files if key.endswith('_occupied') and key[:-9]+'_free' in m.files)
                shape=m[names[0]+'_occupied'].shape
                for i,name in enumerate(names):
                    low,high=m[name+'_height_m'];state=np.zeros(shape,np.uint8)
                    state[m[name+'_free']]=1;state[m[name+'_pending']]=2
                    state[m[name+'_measurement_uncertainty']]=4;state[m[name+'_measured_slice_occupied']]=3
                    oracle=np.zeros(shape,bool);choose=(z>=low)&(z<=high);oracle[tuple(xy[choose].T)]=True
                    assert np.array_equal(oracle,state==3)
                    layers.append(dict(name='底座层' if i==0 else '上身层',height=[float(low),float(high)],state=binary(state,'u1')))
                rgb_path=ROOT/entry['raw_rgb'];depth_path=ROOT/entry['raw_depth']
                # Raw depth preview is explicitly an image, never a free map.
                depth=np.load(depth_path);heat=np.zeros((*depth.shape,3),np.uint8)
                valid=np.isfinite(depth)&(depth>0);t=np.clip((depth[valid]-.25)/2.63,0,1)
                heat[valid]=np.column_stack((255*(1-t),210*np.sin(np.pi*t),255*t)).astype(np.uint8)
                p=m['display_points'];voxels=m['occupied_ijk']
                snapshots.append(dict(sequence=int(m['sequence']),time_s=float(m['time_s']),revision=int(m['map_revision']),
                    geometry_epoch=int(m['geometry_epoch']),pose=m['pose'].tolist(),origin=m['v2_origin_xyz'].tolist(),
                    resolution=m['v2_resolution_xyz'].tolist(),shape=list(shape),point_count=len(p),display_count=len(p),
                    points=binary(p,'<f4'),colors=binary(np.full(p.shape,180,np.uint8),'u1'),
                    occupied=binary(voxels,'<u2'),voxel_count=len(voxels),layers=layers,
                    slice_xy_gzip=binary(xy,'<u2',True),slice_z_gzip=binary(z,'<f8',True),
                    slice_sequence_gzip=binary(m['slice_sequence'],'<u4',True),slice_point_count=len(z),slice_stats=entry['slice_stats'],observed_support=entry['observed_support'],
                    prior_anchor=m['prior_anchor'].tolist(),blocker=entry['query'].get('refinement_counts'),
                    rgb=png(np.asarray(Image.open(rgb_path).resize((640,360)))),depth=png(heat),
                    source_files=[str(file.relative_to(ROOT)),entry['raw_rgb'],entry['raw_depth']] ))
        cases.append(dict(name=case['case'],title='门口05' if case['case'].startswith('door') else '操作区06',
            boxes=cfg['robot']['collision_boxes_base'],margin=cfg['robot']['obstacle_margin_m'],camera=cfg['camera'],snapshots=snapshots))
    library=ROOT/'our_method/third_party/moge2/moge/utils/gradio_3d_viewer/assets/three.module.js'
    template=ROOT/'depth_method/assets/depth_v2_height_slice_viewer.html'
    data=json.dumps(cases,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=template.read_text().replace('__DATASETS__',data).replace('__THREE_MODULE__',
        'data:text/javascript;base64,'+base64.b64encode(library.read_bytes()).decode())
    target=output/'Depth_V2_Height_Slices.html';target.write_text(page)
    receipt=dict(scope='original_coordinate_height_slices_counterfactual_causal_replay_viewer',
        original_capture_base_clearance_mm=60,replay_nominal_base_clearance_mm=20,native_executions=0,
        exact_original_float64_z_membership=True,height_selected_before_xy_rasterization=True,
        arbitrary_slice_creates_free_space=False,source=str(source.relative_to(ROOT)),inputs_sha256=inputs,
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),template,library]},
        output_sha256=sha(target),bytes=target.stat().st_size,
        snapshots=[dict(case=c['name'],sequence=s['sequence'],slice_points=s['slice_point_count'],complete=s['slice_stats']['complete']) for c in cases for s in c['snapshots']])
    (output/'provenance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(target),bytes=target.stat().st_size,snapshots=len(receipt['snapshots']))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.source.resolve(),a.output.resolve())
