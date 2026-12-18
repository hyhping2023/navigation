"""Finish frozen forward-navigation development cases, artifacts and portable HTML."""
import argparse
import os
import subprocess
import sys
import time
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
from rgbnav.evaluation import read_json, write_json, summarize, sha256


def capture_ready(root, project):
    target = root/'policy_model_ready.json'
    if target.exists():
        return
    ready_file, launch_file = project/'run/policy_ready.json', project/'run/policy_launch.json'
    if not ready_file.exists() or not launch_file.exists():
        return
    ready, launch = read_json(ready_file), read_json(launch_file)
    expected = hashlib.sha256(json.dumps(read_json(root/'config.json'), sort_keys=True).encode()).hexdigest()
    if (ready.get('ready') and ready.get('config_sha256') == expected
            and ready.get('pid') == launch['pid'] and str(root/'policy_outputs') in launch['command']):
        write_json(target, ready)
        write_json(root/'policy_ready_capture.json', dict(source=str(ready_file),
            original_record_preserved=True, config_and_owned_process_agree=True,
            captured_at_utc=datetime.now(timezone.utc).isoformat(),
            note='Readiness receipt describes the model process at initialization, not its current liveness.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse successful report steps after an auxiliary failure')
    args = parser.parse_args()
    root = args.evaluation.resolve()
    project = Path(__file__).resolve().parents[1]
    write_json(root/'finalizer_process.json', dict(pid=os.getpid()))
    if args.wait:
        while True:
            capture_ready(root, project)
            f = root/'supervisor.json'
            if f.exists() and read_json(f)['phase'] in ('completed', 'error', 'stopped'):
                break
            time.sleep(10)
        if read_json(f)['phase'] != 'completed':
            write_json(root/'finalizer_status.json', dict(phase='runtime_not_completed'))
            return
    summary = summarize(root)
    assert summary['status'] == 'completed'
    capture_ready(root, project)
    names = ['finalize_validation.py', 'analyze_v6_run.py', 'enrich_v6_test_report.py',
        'analyze_forward_motion.py', 'build_forward_report.py', 'audit_v7_artifacts.py']
    commands = [[sys.executable, str(project/'scripts'/name), '--evaluation', str(root)] for name in names]
    commands.append(['node', str(project/'scripts/check_report.js'), str(root)])
    env = os.environ.copy()
    env.update(PYTHONPATH=str(project), MPLCONFIGDIR=str(root/'.mplconfig'))
    prior = read_json(root/'finalizer_status.json').get('finished', []) if args.resume and (root/'finalizer_status.json').exists() else []
    steps = []
    with (root/'finalization.log').open('a' if args.resume else 'w') as log:
        for command in commands:
            previous = next((p for p in prior if p['command'] == command and p['returncode'] == 0), None)
            if previous is not None:
                steps.append(previous)
                continue
            write_json(root/'finalizer_status.json', dict(phase='running', current=command[1], finished=steps))
            child = subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT)
            steps.append(dict(command=command, returncode=child.returncode))
            log.flush()
            if child.returncode and 'finalize_validation.py' not in command[1]:
                write_json(root/'finalizer_status.json', dict(phase='error', finished=steps))
                raise RuntimeError(command)
    acceptance, report = read_json(root/'acceptance.json'), read_json(root/'forward_report.json')
    final = dict(phase='completed', revision=read_json(root/'config.json')['method_revision'],
        cases=summary['completed_episodes'], strict_successes=report['successes'], collisions=report['collisions'],
        outcomes=summary['outcomes'], runtime_sources_unchanged=acceptance['sources_unchanged_during_rollout'],
        contract_passed=acceptance['contract_passed'], map_replay_passed=read_json(root/'curved_path_audit.json')['passed'],
        artifact_validation_passed=read_json(root/'artifact_validation.json')['passed'],
        browser_validation_passed=read_json(root/'browser_validation.json')['passed'],
        no_ordinary_reverse=report['no_ordinary_reverse'], regressions_passed=read_json(root/'preflight.json')['regressions_passed'],
        reused_development_cases=True, report='index.html', html_sha256=sha256(root/'index.html'),
        html_bytes=(root/'index.html').stat().st_size, completed_at_utc=datetime.now(timezone.utc).isoformat(), finalization_steps=steps)
    write_json(root/'final_completion.json', final)
    write_json(root/'finalizer_status.json', dict(phase='completed', finished=steps))
    write_json(project/'run/current_task_state.json', dict(revision=final['revision'], status='v71_three_cases_completed',
        all_requested_work_complete=False, evaluation=str(root), report=str(root/'index.html'),
        remaining=['Resource cleanup verification','Final documentation']))
    print(final)


if __name__ == '__main__':
    main()
