"""Run the complete original test split with isolated R16 / Isaac workers.

The validated policy and Isaac runtime are used unchanged. Each worker owns one
policy service, one partition of the manifest, and a fresh Kit for each episode.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import fcntl
import html
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.contracts import load_config
from rgbnav.evaluation import prepare, read_json, sha256, summarize, write_json
from rgbnav.rollout import validate_manifest

SCRIPT = Path(__file__).resolve()
BASELINE = ROOT / 'outputs/test_v76_r16_three_stage_10_20261024'


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare_all(folder, policy_gpus, sim_gpus, policy_port, kit_port):
    if not policy_gpus or len(policy_gpus) != len(sim_gpus):
        raise ValueError('Use equally sized nonempty policy and simulation GPU lists')
    if len(set(policy_gpus + sim_gpus)) != len(policy_gpus + sim_gpus):
        raise ValueError('Use a dedicated GPU for each policy and each simulator')
    config_path = ROOT / 'config/method_r16_final.json'
    current = load_config(config_path)
    prior = read_json(BASELINE / 'manifest.json')
    expected = copy.deepcopy(prior['adapter_config'])
    expected['lidar']['rtx_probe'] = current['lidar']['rtx_probe']
    if current != expected:
        raise ValueError('Algorithm settings differ from the validated R16')
    manifest = prepare(folder, 'test_same_layout', config_path, None, 120.)
    validate_manifest(manifest)
    if len(manifest['cases']) != 24:
        raise ValueError('Expected the original 24 accepted test episodes')
    for name, digest in prior['evaluation_source_sha256'].items():
        if manifest['evaluation_source_sha256'].get(name) != digest:
            raise ValueError('Validated R16 runtime source differs: ' + name)
    old = {case['id']: case for case in prior['cases']}
    for case in manifest['cases']:
        if case['id'] in old:
            for key in ('initial_state', 'reference_sha256', 'task'):
                if case[key] != old[case['id']][key]:
                    raise ValueError('Original test initialization/reference differs')
    if len(policy_gpus) > len(manifest['cases']):
        raise ValueError('More workers than episodes')
    settings = current['practical_motion']
    manifest.update(
        baseline_evaluation=str(BASELINE), validated_r16_runtime_unchanged=True,
        validated_r16_source_sha256=prior['evaluation_source_sha256'],
        parameters_changed_during_test=False, automatic_trial_retries=0,
        benchmark_contract_unchanged=True, fresh_holdout_result=False,
        reused_development_case_ids=sorted(old),
        practical_evaluation=dict(
            position_tolerance_m=settings['evaluation_only_position_tolerance_m'],
            heading_tolerance_rad=settings['evaluation_only_heading_tolerance_rad'],
            target_visible_required=True, collision_forbidden=True,
            settled_stop_required=True, reference_endpoint_is_evaluation_only=True,
            no_policy_failure_required=True, original_strict_score_retained=True,
            thresholds_declared_before_rollout=True),
        scope='Complete original 24-case test split in one kitchen; includes previously '
              'used development cases and is not a fresh independent holdout. Full '
              'navigation from original starts with unchanged R16; no terminal research '
              'controller or taught station reference. Synchronous physics pauses during '
              'inference; wall-clock real-time control is not established.')
    write_json(folder / 'manifest.json', manifest)
    workers = []
    (folder / 'episodes').mkdir()
    (folder / 'policy_outputs').mkdir()
    for index, (policy_gpu, sim_gpu) in enumerate(zip(policy_gpus, sim_gpus)):
        worker = folder / 'workers' / f'worker_{index:02d}'
        worker.mkdir(parents=True)
        partition = copy.deepcopy(manifest)
        partition['cases'] = manifest['cases'][index::len(policy_gpus)]
        ids = [c['id'] for c in partition['cases']]
        partition.update(subset=True, purpose='test_subset', parent_full_evaluation=str(folder),
                         case_selection=dict(explicit_ids=ids, selected_ids=ids,
                                             rule='round-robin original ascending test IDs'))
        validate_manifest(partition, test_subset=True)
        write_json(worker / 'manifest.json', partition)
        write_json(worker / 'config.json', current)
        write_json(worker / 'status.json', dict(phase='prepared', expected_episodes=len(ids)))
        (worker / 'episodes').mkdir()
        for case in partition['cases']:
            (folder / 'episodes' / case['id']).symlink_to(
                Path('..') / 'workers' / worker.name / 'episodes' / case['id'])
        workers.append(dict(index=index, folder=str(worker), policy_gpu=policy_gpu,
                            sim_gpu=sim_gpu, policy_port=policy_port+index,
                            kit_port=kit_port+index, case_ids=ids))
    ids = [key for worker in workers for key in worker['case_ids']]
    if len(ids) != len(set(ids)) or set(ids) != {c['id'] for c in manifest['cases']}:
        raise ValueError('Partitions must cover the full test split exactly once')
    write_json(folder / 'parallel_plan.json', dict(workers=workers, container='team-gpu7',
        remote='fyp', fresh_simulator_per_case=True, independent_policy_and_map_state=True,
        automatic_trial_retries=0, source_manifest_sha256=sha256(folder / 'manifest.json')))
    for relative, digest in manifest['evaluation_source_sha256'].items():
        source = ROOT / relative
        if sha256(source) != digest:
            raise ValueError('Frozen source changed: ' + relative)
        target = folder / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for source in (SCRIPT, ROOT / 'scripts/serve_r16_transport.py',
                   ROOT / 'scripts/run_slam_handoff_kit.py', config_path):
        target = folder / 'source_snapshot' / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    write_json(folder / 'preflight.json', dict(passed=True, cases=len(ids),
        validated_runtime_sources=len(prior['evaluation_source_sha256']),
        original_initializations_and_references=True, exact_once_partition=True,
        rendering=manifest['rendering'], strict_protocol=manifest['protocol'],
        practical_evaluation=manifest['practical_evaluation'], prepared_at_utc=now(),
        transport_guard='Reject malformed non-RPC connections; policy dispatch and navigation are unchanged'))
    write_json(folder / 'pipeline_status.json', dict(phase='prepared', expected_episodes=len(ids)))
    return workers


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def kit_worker(folder, index, case_id):
    from scripts.run_slam_handoff_kit import launch_kit, send
    plan = read_json(folder / 'parallel_plan.json')['workers'][index]
    worker = Path(plan['folder'])
    launch = worker / 'logs' / case_id
    launch.mkdir(parents=True, exist_ok=False)
    process = launch_kit(launch, plan['sim_gpu'], plan['kit_port'], threads=4)
    began = time.monotonic()
    full = None
    submitted = False
    marker = worker / 'episodes' / case_id / 'complete.json'
    last_state = None
    last_progress = time.monotonic()
    try:
        while True:
            state = read_json(worker / 'status.json')
            if marker.exists() and state['phase'] in ('completed', 'incomplete'):
                return
            if state['phase'] == 'error':
                raise RuntimeError(state.get('traceback', 'Isaac runtime failed'))
            if (folder / 'STOP').exists():
                raise InterruptedError('Full evaluation STOP requested')
            if process.poll() is not None:
                raise RuntimeError('Kit exited without committing an episode')
            if not submitted:
                with socket.socket() as probe:
                    probe.settimeout(.2)
                    ready = probe.connect_ex(('127.0.0.1', plan['kit_port'])) == 0
                if 'isaacsim.exp.full-' in (launch / 'isaac.log').read_text(errors='replace'):
                    full = full or time.monotonic()
                if ready and full and time.monotonic()-full >= 5:
                    code = ('import sys,asyncio\n' + f'sys.path.insert(0,{str(ROOT)!r})\n' +
                            'from rgbnav.isaac_runtime import run_evaluation\n' +
                            'r16_full_test_task=asyncio.ensure_future(run_evaluation(' +
                            f'{str(worker)!r},policy_port={plan["policy_port"]},limit=1,quit_app=True))\n')
                    (launch / 'submission.log').write_text(send(plan['kit_port'], code))
                    submitted = True
            encoded = json.dumps(state, sort_keys=True)
            if encoded != last_state:
                last_state, last_progress = encoded, time.monotonic()
            if time.monotonic()-last_progress > 600:
                raise TimeoutError('No runtime progress for 10 minutes')
            if time.monotonic()-began > 10800:
                raise TimeoutError('Episode exceeded three-hour infrastructure bound')
            time.sleep(2)
    except BaseException:
        write_json(launch / 'error.json', dict(traceback=traceback.format_exc()))
        raise
    finally:
        terminate(process)


def build_report(folder):
    env = dict(os.environ, MPLCONFIGDIR=str(folder / '.mplconfig'))
    subprocess.run([sys.executable, '-m', 'rgbnav.report', '--evaluation', str(folder), '--videos'],
                   cwd=ROOT, env=env, check=True)
    manifest = read_json(folder / 'manifest.json')
    summary = summarize(folder)
    records = []
    rows = []
    for result in summary['results']:
        states = __import__('numpy').load(folder / 'episodes' / result['id'] / 'trajectory.npz')['states']
        protocol = dict(manifest['protocol'])
        protocol.update({key: manifest['practical_evaluation'][key]
                         for key in ('position_tolerance_m', 'heading_tolerance_rad')})
        from rgbnav.evaluation import classify_stop
        settled = result['policy_stop_time_s'] is not None and (
            result['duration_sim_s']-result['policy_stop_time_s'] >= protocol['stop_settle_seconds']-1e-9)
        practical = classify_stop(stopped=settled,
            collision=bool(result['obstacle_contacts'] or result['obstacle_overlap_paths']),
            unstable=result['outcome']=='unstable', position_error=result['position_error_m'],
            heading_error=result['heading_error_rad'], target_visible=result['final_target_visible_oracle'],
            speed=float(__import__('numpy').linalg.norm(states[-1, 9:11])),
            angular_speed=float(abs(states[-1, 14])), protocol=protocol)
        if result['outcome'] not in ('success', 'stopped_off_goal', 'stopped_target_not_visible',
                                     'stop_not_settled', 'timeout', 'collision', 'unstable'):
            practical = result['outcome']
        record = dict(result, practical_outcome=practical, practical_success=practical=='success')
        records.append(record)
        key = html.escape(result['id'])
        rows.append(f'<tr><td>{key}</td><td>{html.escape(result["target_category"])}</td>'
                    f'<td>{html.escape(result["outcome"])}</td><td>{html.escape(practical)}</td>'
                    f'<td>{100*result["position_error_m"]:.2f}</td><td>{result["heading_error_rad"]:.3f}</td>'
                    f'<td>{result["duration_sim_s"]:.1f}</td>'
                    f'<td><a href="episodes/{key}/front_rgb.mp4">视频</a> · '
                    f'<a href="plots/{key}.png">轨迹</a> · '
                    f'<a href="episodes/{key}/result.json">结果</a></td></tr>')
    write_json(folder / 'full_test_analysis.json', dict(status=summary['status'],
        expected_episodes=len(manifest['cases']), completed_episodes=len(records),
        strict_successes=sum(r['outcome']=='success' for r in records),
        practical_successes=sum(r['practical_success'] for r in records),
        collisions=sum(bool(r['obstacle_contacts'] or r['obstacle_overlap_paths']) for r in records),
        strict_protocol=manifest['protocol'], practical_evaluation=manifest['practical_evaluation'],
        scope=manifest['scope'], results=records))
    analysis = read_json(folder / 'full_test_analysis.json')
    expected = len(manifest['cases'])
    development = manifest['purpose'] == 'development_replay'
    title = 'R16 第一阶段有界倒车开发复测' if development else 'R16 SLAM 全量 test 推理'
    description = ('从原任务起点复测第一阶段有界倒车新版本；开发回归，不能视为全新留出集。'
                   if development else '从原任务起点重跑完整导航，默认 R16 未改；')
    if development and manifest['adapter_config'].get('startup_active_observation',{}).get('enabled'):
        title = 'R16 起点地图选向与小角度补扫开发复测'
        description = '从原任务起点复测地图选择前进／后退及小角度左右补扫；开发回归，不能视为全新留出集。'
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            f'<title>{title}</title><style>'
            'body{font:16px system-ui;margin:36px;line-height:1.6;color:#182232}'
            'table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccd;padding:8px;text-align:left}'
            f'a{{color:#1465ad}}</style><h1>{title}</h1>'
            f'<p>完成 {len(records)}/{expected}；严格成功 {analysis["strict_successes"]}/{expected}；'
            f'实用成功 {analysis["practical_successes"]}/{expected}；碰撞 {analysis["collisions"]}/{expected}。</p>'
            f'<p>{description}120 秒上限，1280×960／2 子帧。'
            '严格评分 8 cm／0.12 rad；实用评分 20 cm／0.30 rad，均要求自主停稳、目标可见且无碰撞、无策略失败。'
            '原 test 包含已用于开发的案例，不作为全新留出集；同步推理暂停物理，不代表墙钟实时控制。</p>'
            '<p><a href="manifest.json">冻结协议与全部案例</a> · <a href="summary.json">原始严格汇总</a> · '
            '<a href="full_test_analysis.json">完整分析</a></p>'
            '<table><thead><tr><th>任务</th><th>目标</th><th>严格结果</th><th>实用结果</th>'
            '<th>位置误差 cm</th><th>朝向误差 rad</th><th>仿真时间 s</th><th>证据</th></tr></thead>'
            '<tbody>' + ''.join(rows) + '</tbody></table></html>')
    (folder / 'index.html').write_text(page)


def execute(folder):
    plan = read_json(folder / 'parallel_plan.json')
    manifest = read_json(folder / 'manifest.json')
    validate_manifest(manifest, development=manifest['purpose']=='development_replay')
    expected = len(manifest['cases'])
    lock = (folder / '.supervisor.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processes = []
    logs = []
    stop = threading.Event()
    began = time.monotonic()
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

    def start(command, log_path, environment=env):
        stream = log_path.open('w')
        logs.append(stream)
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(process)
        write_json(log_path.with_suffix('.launch.json'), dict(pid=process.pid, command=command))
        return process

    def check_sources():
        for relative, digest in manifest['evaluation_source_sha256'].items():
            if sha256(ROOT / relative) != digest:
                raise ValueError('Frozen runtime source changed: ' + relative)

    def run_worker(worker):
        path = Path(worker['folder'])
        for episode_number, case_id in enumerate(worker['case_ids'], 1):
            if stop.is_set() or (folder / 'STOP').exists():
                raise InterruptedError('Evaluation stopped')
            marker = path / 'episodes' / case_id / 'complete.json'
            if marker.exists():
                raise ValueError('Automatic episode retries/resume are disabled')
            write_json(path / 'status.json', dict(phase='launching_isaac', case=case_id))
            write_json(path / 'supervisor.json', dict(phase='running', case=case_id,
                completed_episodes=episode_number-1, expected_episodes=len(worker['case_ids'])))
            command = ['docker', 'exec', '-u', 'ubuntu', plan['container'],
                       '/tmp/kitchen-nav-tools/bin/python', str(SCRIPT), '--output', str(folder),
                       '--kit-worker', str(worker['index']), '--case-id', case_id]
            process = start(command, path / f'{case_id}.worker.log')
            while process.poll() is None:
                if stop.wait(2) or (folder / 'STOP').exists():
                    raise InterruptedError('Evaluation stopped')
            if process.returncode:
                raise RuntimeError(f'Worker {worker["index"]} / {case_id} failed; inspect owned logs')
            if not marker.exists():
                raise RuntimeError('Worker exited without a committed result')
            result = read_json(marker.parent / 'result.json')
            if result['outcome'] in ('policy_error', 'policy_unavailable'):
                raise RuntimeError('Policy failure committed and counted; halt infrastructure for inspection')
            global_number = next(i for i, case in enumerate(manifest['cases'], 1) if case['id']==case_id)
            source = path / 'policy_outputs' / f'episode_{episode_number:03d}_{result["target_category"]}'
            if source.exists():
                (folder / 'policy_outputs' / f'episode_{global_number:03d}_{result["target_category"]}').symlink_to(source)
            print(json.dumps(dict(completed=case_id, outcome=result['outcome'],
                                 duration_sim_s=result['duration_sim_s'])), flush=True)
        write_json(path / 'supervisor.json', dict(phase='completed', completed_episodes=len(worker['case_ids'])))

    try:
        check_sources()
        tunnel_command = ['ssh', '-N', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
                          '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3']
        remote_ports = [port for worker in plan['workers'] for port in
                        (worker['policy_port'], worker['kit_port'], worker['kit_port']+1000)]
        check_ports = ('import socket\n' + f'ports={remote_ports!r}\n' +
                       'for port in ports:\n'
                       '    with socket.socket() as probe:\n'
                       '        probe.bind(("127.0.0.1",port))\n')
        subprocess.run(['docker', 'exec', '-u', 'ubuntu', plan['container'],
            '/tmp/kitchen-nav-tools/bin/python', '-c', check_ports], check=True, timeout=30)
        for worker in plan['workers']:
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', worker['policy_port']))
            port = worker['policy_port']
            tunnel_command += ['-R', f'127.0.0.1:{port}:127.0.0.1:{port}']
        tunnel_command.append(plan['remote'])
        tunnel = start(tunnel_command, folder / 'tunnel.log')
        services = []
        for worker in plan['workers']:
            path = Path(worker['folder'])
            services.append(start([sys.executable, str(ROOT / 'scripts/serve_r16_transport.py'),
                '--config', str(path / 'config.json'),
                '--device', 'cuda:0', '--port', str(worker['policy_port']),
                '--ready', str(path / 'policy_ready.json'), '--diagnostics', str(path / 'policy_outputs')],
                path / 'policy.log', dict(env, CUDA_VISIBLE_DEVICES=str(worker['policy_gpu']))))
        while not all((Path(w['folder']) / 'policy_ready.json').exists() for w in plan['workers']):
            if any(p.poll() is not None for p in services+[tunnel]):
                raise RuntimeError('Policy service or SSH tunnel failed during startup')
            if time.monotonic()-began > 600:
                raise TimeoutError('Policy services startup exceeded 10 minutes')
            write_json(folder / 'pipeline_status.json', dict(phase='loading_models',
                completed_episodes=0, expected_episodes=expected, elapsed_wall_seconds=time.monotonic()-began))
            time.sleep(2)
        with ThreadPoolExecutor(max_workers=len(plan['workers'])) as pool:
            futures = [pool.submit(run_worker, worker) for worker in plan['workers']]
            try:
                while not all(f.done() for f in futures):
                    for future in futures:
                        if future.done():
                            future.result()
                    if any(p.poll() is not None for p in services+[tunnel]):
                        raise RuntimeError('Policy service or SSH tunnel exited')
                    completed = [read_json(folder / 'episodes' / c['id'] / 'result.json')
                        for c in manifest['cases'] if (folder / 'episodes' / c['id'] / 'complete.json').exists()]
                    write_json(folder / 'pipeline_status.json', dict(phase='evaluating', updated_at_utc=now(),
                        completed_episodes=len(completed), expected_episodes=len(manifest['cases']),
                        outcomes=dict(Counter(r['outcome'] for r in completed)),
                        elapsed_wall_seconds=time.monotonic()-began,
                        workers=[dict(index=w['index'], runtime=read_json(Path(w['folder'])/'status.json'))
                                 for w in plan['workers']], automatic_trial_retries=0))
                    time.sleep(5)
                for future in futures:
                    future.result()
            finally:
                stop.set()
        check_sources()
        summary = summarize(folder)
        if summary['status'] != 'completed':
            raise RuntimeError('Full test split did not complete')
        write_json(folder / 'pipeline_status.json', dict(phase='exporting', completed_episodes=expected,
            expected_episodes=expected, elapsed_wall_seconds=time.monotonic()-began))
        for process in services:
            terminate(process)
        build_report(folder)
        write_json(folder / 'pipeline_status.json', dict(phase='completed', completed_episodes=expected,
            expected_episodes=expected, finished_at_utc=now(), elapsed_wall_seconds=time.monotonic()-began,
            frozen_runtime_unchanged=True, automatic_trial_retries=0,
            summary='summary.json', analysis='full_test_analysis.json', report='index.html'))
    except BaseException:
        stop.set()
        write_json(folder / 'pipeline_error.json', dict(traceback=traceback.format_exc()))
        write_json(folder / 'pipeline_status.json', dict(phase='error',
            elapsed_wall_seconds=time.monotonic()-began, error='pipeline_error.json'))
        raise
    finally:
        for worker in plan['workers']:
            path = Path(worker['folder'])
            for launch in path.glob('logs/*/launch.json'):
                record = read_json(launch)
                code = ("from pathlib import Path\nimport os,signal\n" +
                    f"expected=b'--/exts/isaacsim.code_editor.python_server/port={worker['kit_port']}'\n" +
                    "for entry in Path('/proc').iterdir():\n"
                    "    if not entry.name.isdigit():continue\n"
                    "    try:\n"
                    "        args=(entry/'cmdline').read_bytes().split(b'\\0')\n"
                    "        if expected in args and b'/kit/kit' in args[0]:\n" +
                    f"            if os.getpgid(int(entry.name))=={record['pid']}:\n" +
                    f"                os.killpg({record['pid']},signal.SIGTERM)\n" +
                    "    except (FileNotFoundError,ProcessLookupError,PermissionError):pass\n")
                subprocess.run(['docker', 'exec', '-u', 'ubuntu', plan['container'],
                    '/tmp/kitchen-nav-tools/bin/python', '-c', code], capture_output=True, timeout=30)
        for process in reversed(processes):
            terminate(process)
        for stream in logs:
            stream.close()
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--policy-gpus', type=int, nargs='+', default=[0, 1, 2, 3])
    parser.add_argument('--sim-gpus', type=int, nargs='+', default=[4, 5, 6, 7])
    parser.add_argument('--policy-port-base', type=int, default=19600)
    parser.add_argument('--kit-port-base', type=int, default=9130)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--execute-only', action='store_true')
    parser.add_argument('--kit-worker', type=int)
    parser.add_argument('--case-id')
    args = parser.parse_args()
    folder = args.output.resolve()
    if args.kit_worker is not None:
        kit_worker(folder, args.kit_worker, args.case_id)
    elif args.execute_only:
        execute(folder)
    else:
        workers = prepare_all(folder, args.policy_gpus, args.sim_gpus,
                              args.policy_port_base, args.kit_port_base)
        if args.prepare_only:
            print(json.dumps(dict(prepared=24, workers=len(workers), folder=str(folder))))
            return
        command = [sys.executable, str(SCRIPT), '--output', str(folder), '--execute-only']
        with (folder / 'supervisor.log').open('w') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(folder / 'supervisor_launch.json', dict(pid=process.pid, command=command, started_at_utc=now()))
        print(json.dumps(dict(pid=process.pid, cases=24, workers=len(workers), folder=str(folder))))


if __name__ == '__main__':
    main()
