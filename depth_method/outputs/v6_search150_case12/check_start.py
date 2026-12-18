"""Render two shoulder heights at identical recorded case12 starting poses."""
import sys
from pathlib import Path
import json
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent
depth = out.parents[1]
sys.path.insert(0, str(depth / 'scripts'))
import run_v6 as v
from rgbd_v6.lift_experiment import load_exposure, prepare_model
from rgbd_v6.perception import HeightAwareSemanticMemory

source = depth / 'outputs/v6_shoulder_case12_20261203/trial/runs/kitchen20_12'
config = v.config_for_v6(v.read(source / 'derived_config.json'))
profile = v.LiftProfile.for_camera(config)
scene = v.angle_scene(out)
offsets = v.assembly_transforms('team-gpu7', scene)
planned = []
with (source / 'camera_states_eval_only.jsonl').open() as f:
    for line in f:
        pose = json.loads(line)
        i = pose['sequence']
        if i > 45:
            break
        if i % 5 == 0:
            for h in [profile.low_m + .30, profile.high_m]:
                r = v.make_request(config, pose, offsets, profile, len(planned), h)
                r.update(time_s=pose['time_s'], original_sequence=i)
                planned.append(r)
if '--analyze-only' not in sys.argv:
    with v.renderer(out, 'team-gpu7', 4, planned[0], scene) as take:
        for r in planned:
            take(r)
model = prepare_model(config, 5)
rows = []
panel = Image.new('RGB', (2*384, 4*240), '#17212b')
draw = ImageDraw.Draw(panel)
for r in planned:
    seq = r['sequence']
    frame, exposure, audit = load_exposure(out, f'{seq:06d}', config, profile, r)
    detections = model.detect(frame, 'board')
    row = dict(source_sequence=r['original_sequence'], t=r['time_s'], height=r['lift_height_m'],
               audited_descendants=audit['checked_descendants'], detections=len(detections),
               scores=[float(d['score']) for d in detections])
    supported = []
    for d in detections:
        memory = HeightAwareSemanticMemory(config)
        idx, points = memory.merge_capture(frame, exposure, d['mask'], 'board', float(d['score']),
            depth_pose=np.zeros(3), rgb_pose=np.zeros(3), anchor=0,
            slam=SimpleNamespace(source_pose=lambda anchor, pose: pose))
        supported.append(dict(registered_points=len(points), metric=idx is not None))
    row['depth_support'] = supported
    rows.append(row)
    if r['original_sequence'] in (0,15,25,40):
        idx = (0,15,25,40).index(r['original_sequence'])
        pos = (384*(seq%2),240*idx)
        im = frame.rgb.copy()
        for d in detections:
            m = d['mask']
            im[m] = .6*im[m] + .4*np.array([10,245,110])
        panel.paste(Image.fromarray(im).resize((384,216)), pos)
        draw.text((pos[0]+8,pos[1]+218), f"{row['t']:.1f} s    {row['height']:.3f} m    SAM masks {len(detections)}", fill='white')
panel.save(out/'start_views.jpg',quality=92)
v.write(out/'start_visibility.json',dict(scope='paired RTX pose replay, no navigation', rows=rows))
