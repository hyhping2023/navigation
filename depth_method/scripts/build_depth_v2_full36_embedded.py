"""Read-only, offline review: original videos/maps/SAM + causal measured clouds.

This is a presentation export. It never runs navigation or changes map labels.
"""
import argparse
import base64
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'depth_method'))
from rgbdnav.contracts import base_from_optical, transform
from femto_dev.navigation import NativeAdapter, NativeFrame


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def original_payload(path):
    source = path.read_text()
    tail = source.split('<script>const DATA=', 1)[1]
    data, _ = json.JSONDecoder().raw_decode(tail)
    assert len(data) == 1 and not data[0].get('error')
    return data[0]


def finite_json(value):
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,list):return [finite_json(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def presentation_clock(data,folder):
    invalid=[s for s in data['snapshots'] if s['time_s'] is None or not math.isfinite(s['time_s'])]
    if invalid:
        times={}
        for line in (folder/'decisions.jsonl').open():
            r=json.loads(line);times[r['observation_sequence']]=r['observation_time_s']
        for s in invalid:
            # No integrated map exists. Place the *snapshot* at its actual
            # observation timestamp without inventing an evidence timestamp.
            s.update(time_s=times[s['sequence']],map_evidence_time_s=None,uninitialized_map_evidence=True)
    return finite_json(data)


def measured_clouds(folder, snapshots, stride=8):
    config = read(folder / 'derived_config.json')
    # The adapter's self-return mask is part of the original observation contract.
    template_path = folder / 'source_snapshot/depth_method' / config['development']['self_depth_template']
    if not template_path.exists():
        template_path = ROOT / 'depth_method' / config['development']['self_depth_template']
    own_template = np.load(template_path)
    cam = config['camera']; k = np.asarray(cam['K'])
    extrinsic = base_from_optical(cam)
    rgb_cam = deepcopy(cam); rgb_cam['pitch_down_deg'] = config['development']['rgb']['pitch_down_deg']
    rgb_from_depth = np.linalg.inv(base_from_optical(rgb_cam)) @ extrinsic
    rgb_spec = config['development']['rgb']
    kr = np.array([rgb_spec['width'] / (2*np.tan(np.deg2rad(rgb_spec['hfov_deg']/2))),
                   rgb_spec['height'] / (2*np.tan(np.deg2rad(rgb_spec['vfov_deg']/2)))])
    center = np.array([rgb_spec['width']/2, rgb_spec['height']/2])
    vv, uu = np.mgrid[0:cam['height']:stride, 0:cam['width']:stride]
    vv, uu = vv.ravel(), uu.ravel()
    circle = ((uu+.5-cam['width']/2)**2 + (vv+.5-cam['height']/2)**2) <= (cam['width']/2)**2
    vv, uu = vv[circle], uu[circle]
    rays = np.column_stack(((uu+cam['pixel_center_offset']-k[0,2])/k[0,0],
                            (vv+cam['pixel_center_offset']-k[1,2])/k[1,1], np.ones(len(vv))))
    wanted = {s['sequence'] for i, s in enumerate(snapshots) if i % 2 == 0}
    wanted.add(snapshots[-1]['sequence'])
    rows = {}; graphs = {}; cloud = []; provenance = []; checks = []
    for line in (folder/'decisions.jsonl').open():
        row = json.loads(line); seq = row['observation_sequence']
        if seq in wanted or any(s['sequence'] == seq for s in snapshots):
            rows[seq] = row
    for snap in snapshots:
        row = rows[snap['sequence']]; graph = row['slam']
        graphs[str(snap['sequence'])] = dict(revision=graph['correction_revision'],
            offset=graph['map_from_odom'], maps=graph['keyframe_map_poses'], odoms=graph['keyframe_odom_poses'])
    validation_sequences = {min(wanted), sorted(wanted)[len(wanted)//2], max(wanted)}
    adapter = NativeAdapter(config)
    for seq in sorted(wanted):
        row = rows[seq]
        dp = folder/'depth_f32'/f'{seq:06d}.npy'; rp = folder/'rgb'/f'{seq:06d}.png'
        depth = np.load(dp); rgb = np.asarray(Image.open(rp).convert('RGB'))
        z = depth[vv, uu]
        own = np.isfinite(own_template[vv, uu]) & np.isfinite(z) & (abs(z-own_template[vv,uu]) <= config['development']['self_depth_match_tolerance_m'])
        valid = np.isfinite(z) & (z >= cam['depth_min_m']) & (z <= min(cam['depth_max_m'],config['mapping']['integration_max_depth_m'])) & ~own
        optical = rays[valid] * z[valid,None]
        base = transform(optical, extrinsic)
        rgb_points = transform(optical, rgb_from_depth)
        uv = rgb_points[:,:2]/np.maximum(1e-6,rgb_points[:,2:3])*kr + center-.5
        inside = (rgb_points[:,2]>0)&(uv[:,0]>=1)&(uv[:,0]<rgb.shape[1]-2)&(uv[:,1]>=1)&(uv[:,1]<rgb.shape[0]-2)
        colors = np.full((len(base),3), 145, np.uint8)
        colors[inside] = cv2.remap(rgb,uv[inside,0].astype(np.float32).reshape(-1,1),uv[inside,1].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR).reshape(-1,3)
        assert np.isfinite(base).all() and np.max(abs(base),initial=0) < 32
        packed = np.empty((len(base),9), np.uint8)
        quantized = np.rint(base*1000).astype('<i2')
        packed[:,:6] = quantized.view(np.uint8).reshape(-1,6); packed[:,6:] = colors
        graph = row['slam']
        tracked = bool(row['tracking']['tracked'])
        cloud.append(dict(sequence=seq,time_s=row['observation_time_s'],pose=row['estimated_pose_se2'] if tracked else [0.,0.,0.],
            tracked=tracked,tracking_reason=row['tracking']['reason'],
            anchor=max(0,len(graph['keyframe_map_poses'])-1),revision=graph['correction_revision'],
            count=len(base),data=base64.b64encode(packed.tobytes()).decode()))
        provenance.append(dict(sequence=seq,time_s=row['observation_time_s'],tracked=tracked,
            display_scope='SLAM_map' if tracked else 'single_frame_body_coordinates_not_map_fused',
            depth_sha256=sha(dp),rgb_sha256=sha(rp),points=len(base),depth_file=str(dp.relative_to(ROOT))))
        if seq in validation_sequences:
            native = NativeFrame(rgb,depth,row['observation_time_s'],row['observation_time_s'],row['observation_time_s'],seq)
            filtered, points, native_v, native_u, *_ = adapter.project(native)
            native_selected = (native_v % stride == 0) & (native_u % stride == 0)
            expected = transform(points[native_selected],extrinsic)
            assert expected.shape == base.shape and np.allclose(base,expected,rtol=0,atol=1e-7)
            error = float(np.max(abs(quantized/1000-base),initial=0))
            assert error <= .00050001
            checks.append(dict(sequence=seq,points=len(base),adapter_projection_equal=True,max_display_axis_quantization_m=error))
    v2=config['development']['stage2_navigation']['depth_v2']
    full=v2.get('backend_mode')=='full_height_single_map'
    return dict(frames=cloud,graphs=graphs,camera=cam['mount_position_base_m'],
                boxes=[config['robot']['navigation_bounding_box_base']] if full else config['robot']['collision_boxes_base'],
                stride_px=stride,quantization_m=.001,history_display_limit=22000,history_voxel_m=.04,
                history_max_s=v2['full_height_map' if full else 'two_plane']['memory_s']),dict(
                sources=provenance,projection_checks=checks,self_template_sha256=sha(template_path),
                frame_count=len(cloud),point_count=sum(f['count'] for f in cloud),coordinate_source='recorded_causal_RGBD_SLAM_not_GT',
                source_coordinates='base_frame_measured_depth',floor_points_not_lifted=True,
                sampling_affects_planner=False,display_quantization_m=.001)


def refresh(args):
    """Refresh audit metadata/template, preserving all embedded native media."""
    output=args.output.resolve();root=args.root.resolve();old=read(output.with_suffix('.receipt.json'))
    template=(ROOT/'depth_method/report_assets/full36_embedded.html').read_text();before,after=template.split('__PAYLOADS__')
    manifest=[];sources=old['sources'];payload_ids=[];video_ids=[];temporary=output.with_suffix('.refresh')
    with output.open() as original, temporary.open('w') as stream:
        stream.write(before)
        for line in original:
            if line.startswith('<script type="application/octet-stream" id="payload-'):
                opening,encoded=line.split('>',1);index=int(opening.split('payload-')[1].split('"')[0]);payload_ids.append(index)
                data=json.loads(gzip.decompress(base64.b64decode(encoded.split('</script>',1)[0])))
                name=data['summary']['case'];folder=root/'run_v1/native'/name
                if not data['clouds']['frames']:
                    data['clouds'],receipt=measured_clouds(folder,data['snapshots'],args.stride)
                    sources[index].update(receipt)
                audit=read(root/'run_v1'/f'{name}_case_audit.json')
                data['summary']['lease_replay']=audit['lease_replay']
                data=presentation_clock(data,folder)
                packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),compresslevel=6,mtime=0)
                stream.write(opening+'>'+base64.b64encode(packed).decode()+'</script>\n');sources[index]['payload_gzip_bytes']=len(packed)
                s=data['summary'];manifest.append(dict(index=index,name=name,strict=s['strict'],practical=s['practical'],collision=s['contacts'],
                    outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames'],cloud_frames=len(data['clouds']['frames'])))
            elif line.startswith('<script type="application/octet-stream" id="video-'):
                index=int(line.split('id="video-')[1].split('"')[0]);video_ids.append(index)
                assert hashlib.sha256(base64.b64decode(line.split('>',1)[1].split('</script>',1)[0])).hexdigest()==sources[index]['video_sha256']
                stream.write(line)
        assert payload_ids==video_ids==list(range(old['cases']))
        stream.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False,separators=(',',':'))))
    for name,digest in old['score_sha256'].items():assert sha(root/'run_v1/native'/name/'scoring_eval_only.json')==digest
    temporary.replace(output);old.update(sources=sources,output_bytes=output.stat().st_size,output_sha256=sha(output),
        audit_metadata_refreshed=True,invalid_tracking_display='raw_single_frame_body_coordinates_only_not_map_fused',
        uninitialized_map_display_clock='snapshot_observation_time_with_null_map_evidence_time')
    output.with_suffix('.receipt.json').write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(refreshed=True,cases=len(manifest),output=str(output))),flush=True)


def build(args):
    began=time.monotonic(); root=args.root.resolve(); output=args.output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    experiment=read(root/'run_v1/experiment.json'); names=experiment['cases']
    if args.cases: names=[n for n in names if n in args.cases]
    assert names
    template=(ROOT/'depth_method/report_assets/full36_embedded.html').read_text()
    before,after=template.split('__PAYLOADS__')
    manifest=[];receipts=[];temporary=output.with_suffix('.partial')
    source_scores={}
    with temporary.open('w') as stream:
        stream.write(before)
        for i,name in enumerate(names):
            folder=root/'run_v1/native'/name
            source_scores[name]=sha(folder/'scoring_eval_only.json')
            data=original_payload(root/'reports'/f'{name}.html')
            video=data.pop('video'); prefix,encoded=video.split(',',1)
            assert prefix=='data:video/mp4;base64'
            media=base64.b64decode(encoded); video_sha=hashlib.sha256(media).hexdigest()
            clouds,receipt=measured_clouds(folder,data['snapshots'],args.stride)
            data['clouds']=clouds
            # Audit receipts are checked separately; never turn absent replay evidence into a pass.
            audit_path=root/'run_v1'/f'{name}_case_audit.json'
            if audit_path.exists():
                audit=read(audit_path)
                if 'lease_replay' in audit:data['summary']['lease_replay']=audit['lease_replay']
            data=presentation_clock(data,folder)
            packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),compresslevel=6,mtime=0)
            stream.write(f'<script type="application/octet-stream" id="payload-{i}">')
            stream.write(base64.b64encode(packed).decode());stream.write('</script>\n')
            stream.write(f'<script type="application/octet-stream" id="video-{i}">');stream.write(encoded);stream.write('</script>\n')
            s=data['summary'];manifest.append(dict(index=i,name=name,strict=s['strict'],practical=s['practical'],collision=s['contacts'],
                outcome=s['outcome'],sim_seconds=s['sim_seconds'],frames=s['frames'],cloud_frames=receipt['frame_count']))
            receipts.append(dict(case=name,video_sha256=video_sha,video_bytes=len(media),payload_gzip_bytes=len(packed),
                map_snapshots=len(data['snapshots']),semantic_images=len(data['semantics']),**receipt))
            print(json.dumps(dict(case=name,completed=i+1,total=len(names),cloud_frames=receipt['frame_count'],cloud_points=receipt['point_count'],elapsed_s=round(time.monotonic()-began,1))),flush=True)
        stream.write(after.replace('__MANIFEST__',json.dumps(manifest,ensure_ascii=False,separators=(',',':'))))
    for name,digest in source_scores.items():assert sha(root/'run_v1/native'/name/'scoring_eval_only.json')==digest
    temporary.replace(output)
    final=dict(scope='read_only_standalone_visual_export_no_new_navigation',source_root=str(root),output=str(output),
        cases=len(names),strict=sum(c['strict'] for c in manifest),practical=sum(c['practical'] for c in manifest),collisions=sum(c['collision'] for c in manifest),
        original_scores_unchanged=True,all_video_bytes_reused_without_reencoding=True,external_assets_required=False,
        exact_planning_heights_m=[.13,.65],display_slice_half_thickness_default_m=.015,
        display_slice_does_not_change_planner=True,full_height_collision_guarantee=False,
        output_bytes=output.stat().st_size,output_sha256=sha(output),sources=receipts,score_sha256=source_scores,
        elapsed_s=time.monotonic()-began)
    output.with_suffix('.receipt.json').write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),bytes=output.stat().st_size,elapsed_s=final['elapsed_s'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',nargs='*');p.add_argument('--stride',type=int,default=8);p.add_argument('--refresh',action='store_true')
    args=p.parse_args();refresh(args) if args.refresh else build(args)
