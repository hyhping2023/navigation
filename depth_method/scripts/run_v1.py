"""Fixed camera-only V1 entry: source freeze, sensor replay, or streaming policy.

Replay is counterfactual, does not actuate the robot, and cannot score navigation.
stdin mode accepts only an aligned RGB/depth pair, sensor times, sequence and
the receiver's previous applied command. No laser/GT/map/goal-coordinate fields.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))
from rgbdnav.contracts import RGBDFrame, camera_visibility, depth_from_mm, load_config
from rgbdnav.policy import DepthPolicy
from rgbdnav.targets import SAM31Camera


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    before = json.loads((WORKSPACE/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())
    pinned = before['frozen_runtime_source_sha256']
    changed = [name for name, sha in pinned.items() if digest(WORKSPACE/'our_method'/name) != sha]
    if changed: raise RuntimeError('v8final source drift: ' + str(changed))
    if (WORKSPACE/'our_method/config/method.json').read_bytes() != (WORKSPACE/'our_method/config/method_v8final.json').read_bytes():
        raise RuntimeError('Radar canonical/default mismatch')
    paths = (list((ROOT/'rgbdnav').glob('*.py')) + list((ROOT/'scripts').glob('*.py')) +
             list((ROOT/'scenes').glob('*.usda')) + [ROOT/'config/method_v1.json', ROOT/'final_selection.json'])
    hashes = {}
    for path in paths:
        rel = path.relative_to(WORKSPACE); target = folder/'source_snapshot'/rel
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
        hashes[str(rel)] = digest(path)
    for name in pinned:
        path = WORKSPACE/'our_method'/name; target = folder/'source_snapshot/our_method'/name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
    record = dict(revision='rgbd-v1', baseline='v8final', lidar_enabled=False, radar_source_files_verified=len(pinned),
        baseline_source_sha256=pinned, source_sha256=hashes, closed_loop_execution=False,
        camera_visibility=camera_visibility(load_config()['camera']))
    (folder/'manifest.json').write_text(json.dumps(record, indent=2)+'\n')
    return record


def frame_from_recording(episode, obs):
    # Explicit allowlist; never deserialize the observation's pose into policy input.
    rgb = cv2.cvtColor(cv2.imread(str(episode/obs['rgb'])), cv2.COLOR_BGR2RGB)
    mm = cv2.imread(str(episode/obs['depth_mm']), cv2.IMREAD_UNCHANGED)
    return RGBDFrame(rgb, depth_from_mm(mm), obs['time_s'], obs['time_s'], obs['time_s'], int(obs['index']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['prepare', 'replay', 'stdin'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--category', choices=['fridge', 'board', 'sink'], default='fridge')
    p.add_argument('--episode', type=Path); p.add_argument('--max-frames', type=int, default=30)
    p.add_argument('--detector', choices=['sam31', 'none'], default='sam31')
    p.add_argument('--device', default='cuda:0'); args = p.parse_args()
    if args.mode == 'replay' and args.episode is None: p.error('--episode is required in replay mode')
    if args.max_frames < 1: p.error('--max-frames must be positive')
    if args.mode == 'stdin' and args.detector == 'none': p.error('Live semantic navigation requires SAM3.1')
    config = load_config(); record = prepare(args.output)
    if args.mode == 'prepare':
        print(json.dumps({k: record[k] for k in ['revision', 'baseline', 'lidar_enabled', 'radar_source_files_verified', 'camera_visibility']}, indent=2)); return
    detector = SAM31Camera(config, args.device) if args.detector == 'sam31' else None
    policy = DepthPolicy(config, args.category, detector=detector)
    (args.output/'session.json').write_text(json.dumps(dict(epoch=policy.epoch, category=args.category,
        detector=args.detector, mode=args.mode, native_actuation=False,
        warning='Replay commands are counterfactual; the receiver must independently enforce expiry.'), indent=2)+'\n')
    with (args.output/'decisions.jsonl').open('w') as log:
        if args.mode == 'replay':
            observations = (json.loads(line) for line in (args.episode/'observations.jsonl').open())
            decisions = 0
            for i, obs in enumerate(observations):
                if i >= args.max_frames: break
                frame = frame_from_recording(args.episode, obs)
                result = policy.step(frame, obs['applied_vw'])
                decisions += 1
                log.write(json.dumps(result)+'\n'); log.flush()
            print(json.dumps(dict(decisions=decisions,
                last_status=policy.status, native_actuation=False, navigation_score=None)))
        else:
            allowed = {'rgb_png_b64', 'depth_png_b64', 'time_s', 'rgb_time_s', 'depth_time_s', 'sequence', 'applied_vw'}
            for line in sys.stdin:
                packet = json.loads(line)
                if set(packet) != allowed: raise ValueError('Non-camera or missing input fields rejected')
                def png(key):
                    value = cv2.imdecode(np.frombuffer(base64.b64decode(packet[key], validate=True), np.uint8), cv2.IMREAD_UNCHANGED)
                    if value is None: raise ValueError('Invalid PNG sensor payload')
                    return value
                bgr = png('rgb_png_b64')
                frame = RGBDFrame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth_from_mm(png('depth_png_b64')),
                    packet['time_s'], packet['rgb_time_s'], packet['depth_time_s'], packet['sequence']).validate(config)
                result = policy.step(frame, packet['applied_vw'])
                log.write(json.dumps(result)+'\n'); log.flush(); print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
