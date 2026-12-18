"""Controlled fresh-process RGB-D renderer ablations. Run on the native Isaac host."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ISAAC = Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def write(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_optional(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--variant', choices=['isaac_sim', 'high_detail'], default='isaac_sim')
    p.add_argument('--profiles', nargs='+', help='Explicit profile subset for a separate confirmation round')
    p.add_argument('--timeout', type=float, default=240.)
    a = p.parse_args()
    root, baseline, out = a.workspace.resolve(), a.baseline.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'source').mkdir()
    for name in ['benchmark_classroom_render_native.py', 'benchmark_classroom_render_standalone.py',
                 'run_classroom_render_optimization.py']:
        shutil.copy2(root / 'scripts' / name, out / 'source' / name)
    manifest = json.loads((baseline / 'input_manifest.json').read_text())
    for name, record in manifest.items():
        if sha(root / name) != record['sha256']:
            raise RuntimeError('Source export changed since baseline: ' + name)
    write(out / 'input_manifest.json', manifest)
    scenes = {variant: str(baseline / f'{variant}_lit.usda') for variant in ['isaac_sim', 'high_detail']}
    scene_hashes = {name: sha(path) for name, path in scenes.items()}
    audit = json.loads((baseline / 'asset_audit.json').read_text())
    profiles = [
        dict(id='rt2_full_2', label='RT2 / DLSS / 1280×720 / 2子帧', renderer='RealTimePathTracing', aa=3, rgb_resolution=[1280, 720], subframes=2),
        dict(id='rt2_full_1', label='RT2 / DLSS / 1280×720 / 1子帧', renderer='RealTimePathTracing', aa=3, rgb_resolution=[1280, 720], subframes=1),
        dict(id='rt2_half_1', label='RT2 / DLSS / 640×360 / 1子帧', renderer='RealTimePathTracing', aa=3, rgb_resolution=[640, 360], subframes=1),
        dict(id='rt2_no_viewport_1', label='RT2 / 1280×720 / 1子帧 / 关闭默认视口', renderer='RealTimePathTracing', aa=3, rgb_resolution=[1280, 720], subframes=1, disable_viewport_updates=True),
    ]
    if a.profiles:
        if set(a.profiles) - {profile['id'] for profile in profiles}:
            raise ValueError('Unknown profile subset')
        profiles = [profile for profile in profiles if profile['id'] in a.profiles]
    # A balanced order of independent processes; no automatic retries.
    order = [list(range(len(profiles))), list(reversed(range(len(profiles)))),
             [1, 3, 0, 2] if len(profiles) == 4 else list(range(len(profiles)))]
    planned = len(profiles) * 3
    protocol = dict(profiles=profiles, order=order, repeats=3, variant=a.variant, gpu=a.gpu,
        warm_frames=32, render_frames=80, pose_freshness_frames=8, depth_resolution=[512, 512],
        lights='17 original lights enabled, +4EV, unchanged throughout', scenes=scenes, scene_hashes=scene_hashes,
        fresh_process_per_trial=True, automatic_retry=False, physical_steps=0, model_calls=0, navigation_runs=0,
        capture_scope='Pose update + Replicator render await + CPU readback; image encoding and quality calculations excluded',
        settings='Apply after render-product initialization, then assert every warm/measured/pose-change capture',
        excluded_extensions=['isaacsim.robot.policy.examples'],
        caches='Shared existing shader and OS/NFS caches; not a cold-start benchmark',
        previous_comparison=str(baseline), started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(out / 'protocol.json', protocol)
    results = []
    for repeat, indices in enumerate(order, 1):
        for profile_index in indices:
            profile = profiles[profile_index]
            trial = out / f'repeat_{repeat}_{profile["id"]}'
            trial.mkdir()
            memory = subprocess.check_output(['nvidia-smi', f'--id={a.gpu}', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
            if int(memory.strip()) < 12000:
                raise RuntimeError('Selected GPU has less than 12GB free; other processes are left running')
            write(trial / 'job.json', dict(profile=profile, repeat=repeat, scene=scenes[a.variant], variant=a.variant,
                poses=audit['cameras'], gpu=a.gpu, warm_frames=32, render_frames=80))
            env = os.environ.copy()
            for key in ['DISPLAY', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy']:
                env.pop(key, None)
            runtime = Path.home() / '.local/share/isaacsim-nvidia-580.105.08'
            uuids = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
            env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                LD_LIBRARY_PATH=str(runtime / 'usr/lib/x86_64-linux-gnu') + ':' + env.get('LD_LIBRARY_PATH', ''),
                VK_ICD_FILENAMES=str(runtime / 'nvidia-egl-icd.json'),
                __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime / 'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PXR_WORK_THREAD_LIMIT='8',
                PYTHONUNBUFFERED='1', CLASSROOM_RENDER_OUTPUT=str(trial),
                XDG_CACHE_HOME=f'/workspace/wam_nav_recollection/cache/gpu{a.gpu}_classroom_benchmark')
            command = [str(ISAAC / 'python.sh'), '--no-ros-env', str(out / 'source/benchmark_classroom_render_standalone.py')]
            started = time.perf_counter()
            with (trial / 'isaac.log').open('w') as log, (trial / 'gpu_samples.csv').open('w') as telemetry:
                proc = subprocess.Popen(command, cwd=ISAAC, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                monitor = subprocess.Popen(['nvidia-smi', f'--id={a.gpu}', '--query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw',
                    '--format=csv,noheader', '-l', '1'], stdout=telemetry, stderr=subprocess.DEVNULL)
                write(trial / 'process.json', dict(pid=proc.pid, command=command, gpu=a.gpu))
                try:
                    while proc.poll() is None:
                        elapsed = time.perf_counter() - started
                        if elapsed > a.timeout:
                            raise TimeoutError('Owned benchmark exceeded its wall-clock timeout')
                        write(out / 'progress.json', dict(completed=len(results), planned=planned, repeat=repeat,
                            profile=profile['id'], elapsed_s=elapsed, native_progress=read_optional(trial / 'progress.json')))
                        time.sleep(1.)
                    proc.wait()
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=20.)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                    monitor.terminate()
                    monitor.wait(timeout=10.)
            row = dict(repeat=repeat, profile=profile['id'], trial=trial.name, returncode=proc.returncode,
                process_wall_s=time.perf_counter() - started, result=read_optional(trial / 'result.json'),
                failure=read_optional(trial / 'failure.json'))
            results.append(row)
            write(out / 'results.json', dict(protocol=protocol, trials=results))
            print(json.dumps({k: row[k] for k in ['repeat', 'profile', 'returncode', 'process_wall_s', 'failure']}), flush=True)
            if row['returncode'] != 0 or not row['result'] or not row['result']['passed']:
                raise RuntimeError('Trial failed; all evidence retained, no automatic retry')
    for name, record in manifest.items():
        if sha(root / name) != record['sha256']:
            raise RuntimeError('Source export mutated: ' + name)
    if any(sha(scenes[name]) != value for name, value in scene_hashes.items()):
        raise RuntimeError('Baseline scene layer mutated')
    write(out / 'completion.json', dict(passed=True, trials=len(results), measured_rgbd_frames=80 * planned,
        diagnostic_pose_frames=8 * planned, input_files_unchanged=len(manifest), clean_scene_layers_unchanged=2,
        model_calls=0, navigation_runs=0, completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
