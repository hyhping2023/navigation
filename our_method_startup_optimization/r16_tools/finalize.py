"""Wait for frozen trials, map restarted diagnostic counters, then report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from r16_tools.diagnostic_folders import report_aliases
from rgbnav.evaluation import read_json, write_json, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', type=Path, required=True)
    args = p.parse_args()
    root = args.evaluation.resolve()
    project = Path(__file__).resolve().parents[1]
    write_json(root / 'report_mapping_process.json', dict(pid=os.getpid()))
    deadline = time.monotonic() + 14400
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError('Timed out waiting for committed frozen trials')
        try:
            # The detached supervisor may not have written its first status
            # yet. A concurrent status write can also be briefly incomplete.
            status = read_json(root / 'supervisor.json')
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(10)
            continue
        if status['phase'] in ('completed', 'error', 'stopped'):
            if status['phase'] != 'completed':
                raise RuntimeError(status)
            break
        time.sleep(10)
    manifest = read_json(root / 'manifest.json')
    assert all(sha256(project / k) == v for k, v in manifest['evaluation_source_sha256'].items())
    report_aliases(root)
    subprocess.run([sys.executable, str(project / 'scripts/finalize_axis_retest.py'),
                    '--evaluation', str(root)], cwd=project, check=True)


if __name__ == '__main__':
    main()
