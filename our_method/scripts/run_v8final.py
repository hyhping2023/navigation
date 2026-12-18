"""The exclusive v8final lidar entry, using the unchanged original-start runtime."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.contracts import load_config
from rgbnav.evaluation import read_json, sha256, write_json
from scripts.run_startup_reverse_retest import freeze
from scripts.run_r16_test_all import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--execute-only', action='store_true')
    parser.add_argument('--policy-gpus', type=int, nargs='+', default=[0, 1, 2, 3])
    parser.add_argument('--sim-gpus', type=int, nargs='+', default=[4, 5, 6, 7])
    parser.add_argument('--case-ids', nargs='+', default=[
        'task_000112_a00', 'task_000049_a00', 'task_000127_a00', 'task_000009_a00'])
    args = parser.parse_args()
    config_path = ROOT / 'config/method_v8final.json'
    current = load_config(config_path)
    if current['method_revision'] != 'v8final' or current != load_config():
        parser.error('The default and canonical configurations must both be v8final')
    if not 1 <= len(args.case_ids) <= 4:
        parser.error('Use one to four explicit original-start development cases')
    folder = args.output.resolve()
    if args.execute_only:
        if read_json(folder / 'manifest.json')['adapter_config'] != current:
            parser.error('Only a manifest frozen with the current v8final configuration can execute')
    else:
        freeze(folder, args.case_ids, args.policy_gpus, args.sim_gpus, config_path)
        source = Path(__file__).resolve()
        shutil.copy2(source, folder / 'source_snapshot/scripts/run_v8final.py')
        write_json(folder / 'release_registration.json', dict(
            selected_revision='v8final', origin_revision='v7.6-r16-targeted-startup-observations-v15',
            selection_sha256=sha256(ROOT / 'final_selection.json'),
            canonical_config_sha256=sha256(config_path),
            entry_source='scripts/run_v8final.py', entry_sha256=sha256(source),
            algorithm_changed_from_origin=False))
    if not args.prepare_only:
        execute(folder)


if __name__ == '__main__':
    main()
