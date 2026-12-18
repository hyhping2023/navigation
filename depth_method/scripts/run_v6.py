"""Capture and evaluate the V6 lift experiment in the original case12 scene."""
import argparse
import copy
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEPTH = ROOT / 'depth_method'
PARENT = DEPTH / 'releases/rgbd-v4final/source'
TRIAL = DEPTH / 'outputs/v5_service_staging_20261119/trial'
CASE = TRIAL / 'runs/kitchen20_12'
SCENE = TRIAL / 'scene_input.usda'
BASE = '/World/L1Air/DemoPhysics/Base'
ASSEMBLY = {
    'FrozenVisual/Chassis': False,
    'FrozenVisual/AssemblyAdapter': False,
    'FrozenVisual/SDKModel': True,
    'FemtoBoltMount': True,
}
V5 = DEPTH / 'releases/rgbd-v5final/source/depth_method'
sys.path[:0] = [str(PARENT / 'depth_method'), str(PARENT / 'our_method'), str(V5), str(DEPTH)]

from rgbd_v6.lift import ANGLE_ASSETS, LiftProfile, LiftSample, capture_height, config_for_v6, optical_extrinsic
from rgbdnav.contracts import pose_matrix


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def container_command(container, arguments, gpu=None):
    device = [] if gpu is None else ['-e', f'CUDA_VISIBLE_DEVICES={gpu}']
    return ['docker', 'exec', '--user', 'ubuntu', '-e', 'PYTHONDONTWRITEBYTECODE=1',
            *device, container, 'bash', '-c', 'source /home/ubuntu/isaaclab3-sim62.env\nexec '
            + shlex.join(['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python', *map(str, arguments)])]


def assembly_transforms(container, scene):
    script = """
import json
import sys
from pxr import Usd, UsdGeom

stage = Usd.Stage.Open(sys.argv[1])
cache = UsdGeom.XformCache()
base = sys.argv[2]
inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(base)).GetInverse()
matrices = {}
for suffix in sys.argv[3:]:
    prim = stage.GetPrimAtPath(base + '/' + suffix)
    if not prim:
        raise ValueError(f'Unknown assembly node {suffix}')
    matrix = cache.GetLocalToWorldTransform(prim) * inverse
    matrices[suffix] = [list(row) for row in matrix]
print(json.dumps(matrices))
"""
    command = container_command(container, ['-c', script, scene, BASE, *ASSEMBLY])
    return json.loads(subprocess.check_output(command, text=True))


def make_request(config, original, offsets, profile, sequence, height, period_s=.5):
    camera = np.asarray(original['cameras']['Depth']['matrix'])
    yaw = math.atan2(-camera[2, 1], -camera[2, 0])
    base = camera[3, :2] - pose_matrix([0., 0., yaw])[:2, 0] * config['camera']['mount_position_base_m'][0]
    world_from_base = pose_matrix([*base, yaw])
    original_base = np.asarray(original['bodies'][BASE])
    request = copy.deepcopy(original)
    request.update(sequence=sequence, time_s=sequence * period_s, lift_height_m=height, policy_input=False)
    for label, spec in request['cameras'].items():
        pitch = config['development']['rgb']['pitch_down_deg'] if label == 'RGB' else config['camera']['pitch_down_deg']
        optical = optical_extrinsic(dict(config['camera'], pitch_down_deg=pitch), height)
        spec['matrix'] = ((world_from_base @ optical) @ np.diag([1., -1., -1., 1.])).T.tolist()
    del request['bodies'][BASE]
    for suffix, travels in ASSEMBLY.items():
        matrix = np.asarray(offsets[suffix]) @ original_base
        if travels:
            matrix[3, 2] += height - profile.low_m
        request['bodies'][f'{BASE}/{suffix}'] = matrix.tolist()
    return request


def wait_for(path, process, timeout):
    deadline = time.monotonic() + timeout
    while not path.exists():
        error = path.with_name(path.name.removesuffix('.response.npz') + '.error.json')
        if error.exists():
            raise RuntimeError(error.read_text())
        if process.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(f'Renderer did not produce {path} (exit {process.poll()})')
        time.sleep(.15)


def stationary_requests(config, pose, offsets, profile, feedback):
    if feedback is None:
        steps = math.ceil((profile.high_m - profile.low_m) / (profile.speed_m_s * .5))
        heights = [profile.low_m + (profile.high_m - profile.low_m) * step / steps
                   for step in [*range(steps + 1), *range(steps - 1, -1, -1)]]
        return [make_request(config, pose, offsets, profile, sequence, height)
                for sequence, height in enumerate(heights)]
    rows = read(feedback)['samples']
    samples = [LiftSample(row['time_s'] - rows[0]['time_s'], profile.low_m + row['measured_m']) for row in rows]
    times = [sample.time_s for sample in samples]
    planned = []
    for sequence in range(int((times[-1] + 1e-9) * 2) + 1):
        stamp = min(sequence * .5, times[-1])
        index = int(np.searchsorted(times, stamp))
        pair = samples[max(index - 1, 0)], samples[index]
        height = capture_height(stamp, *pair, profile)
        request = make_request(config, pose, offsets, profile, sequence, height)
        request.update(time_s=stamp, lift_feedback=[vars(sample) for sample in pair])
        planned.append(request)
    return planned


def angle_scene(output):
    scene = output / 'v6_angle_scene.usda'
    scene.write_text(f'#usda 1.0\n(\n    subLayers = [@{ANGLE_ASSETS / "mount.usda"}@, @{SCENE}@]\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n')
    return scene


@contextmanager
def renderer(output, container, gpu, template, scene):
    write(output / 'camera_template.json', template)
    source = (DEPTH / 'compat/isaaclab3_sim62/renderer_service.py').read_text()
    # The fixed assembly adapter is a nonuniformly scaled cube. Factor out its
    # authored scale before quaternion extraction; FrameView reapplies scale.
    original_pose = 'm=Gf.Matrix4d(*np.asarray(matrix).reshape(-1).tolist());q=m.ExtractRotationQuat()'
    normalized_pose = ('rigid=np.asarray(matrix,dtype=float).copy()\n'
                       '            rigid[:3,:3]/=np.linalg.norm(rigid[:3,:3],axis=1)[:,None]\n'
                       '            m=Gf.Matrix4d(*rigid.reshape(-1).tolist());q=m.ExtractRotationQuat()')
    if source.count(original_pose) != 1:
        raise RuntimeError('Unexpected renderer pose function')
    script = output / 'v6_renderer.py'
    script.write_text(source.replace(original_pose, normalized_pose))
    command = container_command(container, [script, '--output', output, '--scene', scene,
        '--camera-template', output / 'camera_template.json', '--backend', 'isaacsim_rtx',
        '--audit-body-poses', '--device', 'cuda:0',
        f'--kit_args=--/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false '
        '--/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 '
        '--/app/settings/persistent=false'], gpu)
    with (output / 'renderer.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_for(output / 'ready.json', process, 300)

            def take(request):
                stem = f'{request["sequence"]:06d}'
                write(output / (stem + '.request.json'), request)
                wait_for(output / (stem + '.response.npz'), process, 120)
                return stem

            yield take
        finally:
            (output / 'STOP').touch()
            process.wait(timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['capture', 'evaluate', 'approach', 'transfer'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--container', default='team-gpu7')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--sam-gpu', type=int, default=1)
    parser.add_argument('--lift-feedback', type=Path, help='Measured PhysX lift trace for stationary capture')
    parser.add_argument('--recorded-odometry', action='store_true',
                        help='Use the source run sensor-estimated poses during transfer replay')
    args = parser.parse_args()
    if args.lift_feedback is not None and args.mode != 'capture':
        parser.error('--lift-feedback applies to stationary capture')
    if args.recorded_odometry and args.mode != 'transfer':
        parser.error('--recorded-odometry applies to transfer replay')
    output = args.output.resolve()
    if args.mode == 'evaluate':
        from rgbd_v6.lift_experiment import evaluate
        evaluate(output, args.gpu)
        return
    config = config_for_v6(read(CASE / 'derived_config.json'))
    profile = LiftProfile.for_camera(config)
    with (CASE / 'camera_states_eval_only.jsonl').open() as stream:
        poses = {row['sequence']: row for row in map(json.loads, stream)
                 if args.mode == 'transfer' or 440 <= row['sequence'] <= 698}
    output.mkdir(parents=True, exist_ok=False)
    scene = angle_scene(output)
    offsets = assembly_transforms(args.container, scene)
    write(output / 'config.json', config)
    if args.mode == 'capture':
        planned = stationary_requests(config, poses[698], offsets, profile, args.lift_feedback)
        with renderer(output, args.container, args.gpu, planned[0], scene) as take:
            for request in planned:
                take(request)
    else:
        from rgbd_v6.lift_experiment import approach
        period = .2
        changes = None
        if args.mode == 'transfer':
            handovers = read(CASE / 'continuous_handovers_eval_only.json')
            changes = [(0, handovers[0]['source'])]
            changes.extend((item['sequence'] + 1, item['target']) for item in handovers)
            path = [poses[sequence] for sequence in range(0, max(poses) + 1, 2)]
        else:
            path = [poses[sequence] for sequence in range(440, 699, 2)]
        recorded_odometry = None
        if args.recorded_odometry:
            with (CASE / 'decisions.jsonl').open() as stream:
                recorded_odometry = {
                    row['observation_sequence']: (
                        row['estimated_pose_se2'], row['tracking']['tracked'])
                    for row in map(json.loads, stream)
                }
        first = make_request(config, path[0], offsets, profile, 0, profile.high_m)
        with renderer(output, args.container, args.gpu, first, scene) as take:
            approach(output, config, profile, args.sam_gpu, path, take,
                     lambda pose, sequence, height: make_request(config, pose, offsets, profile, sequence, height, period),
                     period, changes=changes, recorded_odometry=recorded_odometry)


if __name__ == '__main__':
    main()
