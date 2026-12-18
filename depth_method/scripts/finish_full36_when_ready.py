"""Wait for independent native/render/audit workers, then build final evidence."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / 'depth_method/outputs/femto_full36_20261029_preflight_v1'
NATIVE = ROOT / 'depth_method/outputs/femto_full36_native_20261029_v1'
REPORT = ROOT / 'depth_method/outputs/femto_full36_review_20261029_v1'


def main():
    ids = [c['id'] for c in json.loads((PRE / 'setup_manifest.json').read_text())['cases']]
    while True:
        native = sum((NATIVE / name / 'result.json').exists() for name in ids)
        media = sum((REPORT / 'media' / name / 'complete.json').exists() for name in ids)
        audit = sum((PRE / 'leases' / (name + '.json')).exists() for name in ids)
        (PRE / 'finalizer_progress.json').write_text(json.dumps(dict(native=native, videos=media, audits=audit, time=time.time())) + '\n')
        if native == media == audit == 36 and (PRE / 'lease_batch_receipt.json').exists():
            break
        time.sleep(15)
    steps = [
        [sys.executable, str(ROOT / 'depth_method/scripts/validate_full36_experiment.py'), '--round', str(NATIVE), '--output', str(PRE / 'validation_final.json')],
        [sys.executable, str(ROOT / 'depth_method/scripts/build_full36_report.py')],
        ['node', '/tmp/femto_full36_browser_qa.js', str(REPORT)],
        [sys.executable, str(ROOT / 'depth_method/scripts/complete_full36_receipt.py')],
        [sys.executable, str(ROOT / 'depth_method/scripts/document_full36_completion.py')],
    ]
    for index, command in enumerate(steps):
        with (PRE / f'finalizer_step_{index}.log').open('w') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            (PRE / 'finalizer_failure.json').write_text(json.dumps(dict(step=index, command=command, returncode=result.returncode), indent=2) + '\n')
            raise SystemExit(result.returncode)
    (PRE / 'finalizer_complete.json').write_text(json.dumps(dict(complete=True, time=time.time())) + '\n')


if __name__ == '__main__':
    main()
