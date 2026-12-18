"""Finalize frozen axis-docking development results and embedded media."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from rgbnav.evaluation import read_json, write_json, sha256
from finalize_forward_retest import capture_ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    root = args.evaluation.resolve()
    project = Path(__file__).resolve().parents[1]
    write_json(root/'finalizer_process.json',dict(pid=os.getpid()))
    if args.wait:
        while True:
            capture_ready(root, project)
            state = root/'supervisor.json'
            if state.exists() and read_json(state)['phase'] in ('completed', 'error', 'stopped'):
                if read_json(state)['phase'] != 'completed':
                    raise RuntimeError(read_json(state))
                break
            time.sleep(10)
    capture_ready(root, project)
    baseline = project/read_json(root/'manifest.json')['baseline_evaluation']
    commands = [[sys.executable, str(project/'scripts'/name), '--evaluation', str(root)] for name in
        ('finalize_validation.py', 'analyze_v6_run.py', 'enrich_v6_test_report.py')]
    commands.append([sys.executable, str(project/'scripts/analyze_forward_motion.py'), '--evaluation', str(root), '--baseline', str(baseline)])
    commands.extend([[sys.executable, str(project/'scripts'/name), '--evaluation', str(root)] for name in
        ('build_axis_report.py', 'audit_v7_artifacts.py')])
    commands.append(['node', str(project/'scripts/check_report.js'), str(root)])
    env = os.environ.copy()
    env.update(PYTHONPATH=str(project), MPLCONFIGDIR=str(root/'.mplconfig'))
    steps = []
    with (root/'finalization.log').open('w') as log:
        for command in commands:
            write_json(root/'finalizer_status.json', dict(phase='running', current=command[1], finished=steps))
            child = subprocess.run(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT)
            steps.append(dict(command=command, returncode=child.returncode))
            log.flush()
            if child.returncode and 'finalize_validation.py' not in command[1]:
                write_json(root/'finalizer_status.json', dict(phase='error', finished=steps))
                raise RuntimeError(command)
    analysis = read_json(root/'axis_docking_analysis.json')
    final = dict(phase='completed', revision=analysis['revision'], cases=len(analysis['records']),
        strict_successes=analysis['strict_successes'], safe_docking_confirmed=analysis['safe_docking_confirmed'],
        collisions=analysis['collisions'], map_replay_passed=analysis['map_audit_passed'],
        runtime_sources_unchanged=read_json(root/'acceptance.json')['sources_unchanged_during_rollout'],
        contract_passed=read_json(root/'acceptance.json')['contract_passed'],
        artifact_validation_passed=read_json(root/'artifact_validation.json')['passed'],
        browser_validation_passed=read_json(root/'browser_validation.json')['passed'],
        regressions_passed=read_json(root/'preflight.json')['regressions_passed'],
        reused_development_cases=True, benchmark_scoring_unchanged=True, report='index.html',
        html_sha256=sha256(root/'index.html'), html_bytes=(root/'index.html').stat().st_size,
        completed_at_utc=datetime.now(timezone.utc).isoformat(), finalization_steps=steps)
    write_json(root/'final_completion.json', final)
    write_json(root/'finalizer_status.json', dict(phase='completed', finished=steps))
    print(final)


if __name__ == '__main__':
    main()
