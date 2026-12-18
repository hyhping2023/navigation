"""Offline RGB-D / occupied-voxel / height-projection viewer; no policy changes."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbdnav.contracts import base_from_optical,pose_matrix,transform


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def binary(a,dtype):return base64.b64encode(np.ascontiguousarray(a,dtype=dtype).tobytes()).decode()
def png(a):
    buffer=io.BytesIO();Image.fromarray(a).save(buffer,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def build(source,output):
    output.mkdir(parents=True,exist_ok=False);cases=[];inputs={};checks=[]
    for name,title in [('door_cold_start_05','门口05'),('workarea_random_cold_start_06','操作区06')]:
        folder=source/'native'/name;cfg=json.loads((folder/'derived_config.json').read_text())
        rows={r['observation_sequence']:r for r in map(json.loads,(folder/'decisions.jsonl').read_text().splitlines())}
        eligible=[]
        for file in sorted((folder/'maps').glob('*.npz')):
            with np.load(file,allow_pickle=False) as m:
                seq=int(m['sequence']);row=rows.get(seq)
                if (row and row['tracking']['tracked'] and abs(float(m['time_s'])-row['observation_time_s'])<1e-8
                        and np.allclose(m['pose'],row['estimated_pose_se2'],atol=1e-8,rtol=0)):
                    eligible.append((file,seq))
        selected=[eligible[i] for i in sorted(set([0,len(eligible)//2,len(eligible)-1]))]
        snapshots=[];adapter=NativeAdapter(cfg)
        for file,seq in selected:
            row=rows[seq];stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
            rgb_path=folder/'rgb'/f'{seq:06d}.png';depth_path=folder/'depth_f32'/f'{seq:06d}.npy'
            raw=NativeFrame(np.asarray(Image.open(rgb_path).convert('RGB')),np.load(depth_path),stamp,stamp,stamp,int(seq))
            aligned=adapter.aligned_depth_grid(raw);depth=aligned.depth_m;k=np.asarray(cfg['camera']['K'])
            v,u=np.nonzero(np.isfinite(depth)&(depth>=cfg['camera']['depth_min_m'])&(depth<=cfg['camera']['depth_max_m']))
            z=depth[v,u];optical=np.column_stack(((u+.5-k[0,2])*z/k[0,0],(v+.5-k[1,2])*z/k[1,1],z))
            points=transform(optical,pose_matrix(pose)@base_from_optical(cfg['camera']))
            color=aligned.rgb[v,u].copy();color[~adapter.color_mask[v,u].astype(bool)]=[166,185,201]
            # Display-only representatives. The archived navigation map is
            # loaded independently; it is never reconstructed from this subset.
            _,ids=np.unique(np.floor(points/.01).astype(np.int32),axis=0,return_index=True);ids.sort()
            # Native depth heatmap has the same self-mask and invalid rays.
            heat=np.zeros((*depth.shape,3),np.uint8);t=np.clip((z-.25)/(2.88-.25),0,1)
            heat[v,u]=np.column_stack((255*(1-t),210*np.sin(np.pi*t),255*t)).astype(np.uint8)
            with np.load(file,allow_pickle=False) as m:
                occupied=m['occupied_ijk'];origin=m['v2_origin_xyz'];resolution=m['v2_resolution_xyz']
                layers=[]
                names=sorted(key[:-9] for key in m.files if key.endswith('_occupied') and key[:-9]+'_free' in m.files)
                shape=m[names[0]+'_occupied'].shape
                for index,key in enumerate(names):
                    low,high=m[key+'_height_m'];expected=np.zeros(shape,bool)
                    zlo=origin[2]+occupied[:,2]*resolution[2];zhi=zlo+resolution[2]
                    relevant=(zhi>=low-1e-12)&(zlo<=high+1e-12)
                    expected[tuple(occupied[relevant,:2].T)]=True
                    assert np.array_equal(expected,m[key+'_occupied']),'Projection differs from archived layer'
                    state=np.zeros(shape,np.uint8);state[m[key+'_free']]=1;state[m[key+'_pending']]=2;state[m[key+'_occupied']]=3
                    layers.append(dict(name='底座层' if index==0 else '上身层',height=[float(low),float(high)],state=binary(state,'u1')))
                    checks.append(dict(case=name,sequence=seq,layer=key,projection_matches_archive=True,
                                       occupied_cells=int(expected.sum()),free_cells=int((state==1).sum())))
                blocker=json.loads(str(m['v2_current_required_volume_json']))
                snapshots.append(dict(sequence=seq,time_s=stamp,revision=int(m['map_revision']),
                    geometry_epoch=int(m['geometry_epoch']),pose=pose.tolist(),origin=origin.tolist(),resolution=resolution.tolist(),
                    shape=list(shape),point_count=len(points),display_count=len(ids),points=binary(points[ids],'<f4'),
                    colors=binary(color[ids],'u1'),occupied=binary(occupied,'<u2'),voxel_count=len(occupied),layers=layers,
                    rgb=png(np.asarray(Image.open(rgb_path).resize((640,360)))),depth=png(heat),
                    prior_anchor=m['prior_anchor'].tolist(),blocker=blocker.get('refinement_counts'),
                    source_files=[str(p.relative_to(ROOT)) for p in [file,rgb_path,depth_path]]))
            for p in [file,rgb_path,depth_path,folder/'derived_config.json',folder/'decisions.jsonl']:
                inputs[str(p.relative_to(ROOT))]=sha(p)
        cases.append(dict(name=name,title=title,boxes=cfg['robot']['collision_boxes_base'],margin=cfg['robot']['obstacle_margin_m'],
            camera=cfg['camera'],snapshots=snapshots))
    library=ROOT/'our_method/third_party/moge2/moge/utils/gradio_3d_viewer/assets/three.module.js'
    template=ROOT/'depth_method/assets/depth_v2_projection_viewer.html'
    data=json.dumps(cases,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page=template.read_text().replace('__DATASETS__',data).replace('__THREE_MODULE__',
        'data:text/javascript;base64,'+base64.b64encode(library.read_bytes()).decode())
    target=output/'Depth_V2_3D_to_2D.html';target.write_text(page)
    receipt=dict(scope='offline_existing_RGBD_and_archived_3d_navigation_map_visualization',
        source_round=str(source.relative_to(ROOT)),source_body_clearance_mm=60,current_20mm_geometry_not_executed=True,
        no_new_native_execution=True,no_GT_geometry_or_pose=True,point_display_resolution_m=.01,
        display_downsampling_changes_navigation_map=False,projection_uses_complete_voxel_height_intervals=True,
        custom_projection_creates_free_space=False,checks=checks,inputs_sha256=inputs,
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),template,library]},
        output=str(target.relative_to(ROOT)),output_sha256=sha(target),standalone=True,
        cases=[dict(name=c['name'],snapshots=[dict(sequence=s['sequence'],time_s=s['time_s'],raw_points=s['point_count'],
             display_points=s['display_count'],occupied_voxels=s['voxel_count']) for s in c['snapshots']]) for c in cases])
    (output/'provenance.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(target),bytes=target.stat().st_size,projections_checked=len(checks),cases=receipt['cases']),ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'depth_method/outputs/depth_v2_system_20261101_v1/native_round_v2')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.source.resolve(),a.output.resolve())
