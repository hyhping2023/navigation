"""Correct report-only orbit handedness and embed matching RGB camera views.

Archived reports and all navigation inputs/results remain unchanged.
"""
import argparse
import base64
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'depth_method'))
from rgbdnav.contracts import base_from_optical


OLD_PROJECTION = 'h*.65+(v*st-p[2]*ct)*scale,v*ct+p[2]*st'
NEW_PROJECTION = 'h*.65-(v*st+p[2]*ct)*scale,v*ct-p[2]*st'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embed_camera(data, folder=None):
    folder = Path(folder) if folder is not None else Path(data['summary']['ray_replay']['source_case'])
    config = json.loads((folder / 'derived_config.json').read_text())
    rgb = config['development']['rgb']
    cam = copy.deepcopy(config['camera'])
    cam['pitch_down_deg'] = rgb['pitch_down_deg']
    optical_from_base = np.linalg.inv(base_from_optical(cam))
    fx = rgb['width'] / (2 * np.tan(np.deg2rad(rgb['hfov_deg'] / 2)))
    fy = rgb['height'] / (2 * np.tan(np.deg2rad(rgb['vfov_deg'] / 2)))
    data['clouds']['rgb_camera_view'] = dict(
        width=rgb['width'], height=rgb['height'], fx=fx, fy=fy,
        cx=rgb['width'] / 2, cy=rgb['height'] / 2,
        optical_from_base=optical_from_base.tolist(),
        scope='recorded_RGB_camera_nominal_calibration_same_source_frame')
    sources = []
    for frame in data['clouds']['frames']:
        path = folder / 'rgb' / f"{frame['sequence']:06d}.png"
        frame['camera_rgb'] = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode()
        sources.append(dict(sequence=frame['sequence'], rgb_sha256=sha(path)))
    return dict(case=data['summary']['case'], sources=sources,
                optical_rotation_determinant=float(np.linalg.det(optical_from_base[:3, :3])))


def replace_once(source, before, after):
    assert source.count(before) == 1, before[:120]
    return source.replace(before, after)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert args.source.resolve() != args.output.resolve()
    if args.output.exists():
        raise FileExistsError('Preserve prior presentation artifacts')
    source = args.source.read_text()
    receipts = []
    def payload(match):
        data = json.loads(gzip.decompress(base64.b64decode(match[2])))
        original = copy.deepcopy(data)
        receipts.append(embed_camera(data))
        check = copy.deepcopy(data)
        del check['clouds']['rgb_camera_view']
        for frame in check['clouds']['frames']:
            del frame['camera_rgb']
        assert check == original
        packed = gzip.compress(json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        return match[1] + base64.b64encode(packed).decode() + match[3]
    result = re.sub(r'(<script type="application/octet-stream" id="payload-\d+">)(.*?)(</script>)', payload, source, flags=re.S)
    result = replace_once(result, OLD_PROJECTION, NEW_PROJECTION)
    result = replace_once(result, "$('topView').onclick=()=>{tilt=Math.PI/2;drawCloud()}",
                          "$('topView').onclick=()=>{leaveCameraView();az=0;tilt=Math.PI/2;drawCloud()}")
    result = replace_once(result, "$('resetView').onclick=()=>{az=-.8;", "$('resetView').onclick=()=>{leaveCameraView();az=-.8;")
    result = replace_once(result, '<button id="resetView">复位视角</button>',
                          '<label><input id="cameraView" type="checkbox">RGB相机同视角</label><label><input id="cameraBackground" type="checkbox" checked>叠加同帧RGB</label><button id="resetView">自由视角</button>')
    result = replace_once(result, '<button id="topView">俯视</button>', '<button id="topView">俯视（与2D图同向）</button>')
    result = replace_once(result, 'stats.cloudDraws++;', "stats.cloudDraws++;if($('cameraView').checked){drawCameraCloud(ctx,w,h);return}stats.cameraView=false;")
    result = replace_once(result, "const path=(points,color,width=1,dash=[])=>", "window.__cloudProjection=project;const path=(points,color,width=1,dash=[])=>")
    result = replace_once(result, "for(let v=-3;v<=3;v+=.5)", "for(const [p,label,color]of[[[cx+.6,cy,0],'地图 +X','#ffbb83'],[[cx,cy+.6,0],'地图 +Y','#8fe6b7'],[[cx,cy,.6],'高度 +Z','#8fcbff']]){path([[cx,cy,0],p],color,2);const v=project(p);ctx.fillStyle=color;ctx.fillText(label,v[0]+4,v[1]-4)}for(let v=-3;v<=3;v+=.5)")
    result = replace_once(result, '<p class="muted">拖动旋转，滚轮缩放。',
                          '<p class="note">已修正三维画布的纵向投影符号。俯视现在与下方二维图一致：+X向右、+Y向上。勾选“RGB相机同视角”可将当前单帧实测点按原RGB相机参数投回同一帧照片，直接核对左右；使用记录的名义相机参数，不代表实机标定验收。</p><p class="muted">拖动旋转，滚轮缩放。')
    asset = ROOT / 'depth_method/report_assets/cloud_camera_view.js'
    result = replace_once(result, "$('group').onchange=", asset.read_text() + "\n$('group').onchange=")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result)
    receipt = dict(scope='presentation_only_orbit_handedness_and_matching_RGB_view',
                   source=str(args.source.resolve()), source_sha256=sha(args.source),
                   output_sha256=sha(args.output), script_sha256=sha(Path(__file__)),
                   camera_js_sha256=sha(asset), cases=receipts,
                   original_payload_unchanged_except_added_camera_display_data=True,
                   new_native_runs=0, new_model_calls=0, map_labels_changed=False)
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output), cases=len(receipts)), ensure_ascii=False))


if __name__ == '__main__':
    main()
