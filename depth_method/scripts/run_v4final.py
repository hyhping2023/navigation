"""Verify and prepare the selected RGB-D v4 final release."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verified_entry():
    selection = read(ROOT / 'depth_method/v4_final_selection.json')
    if selection['selected_version'] != 'rgbd-v4final':
        raise ValueError('Unexpected final selection')
    if sha(Path(__file__)) != selection['entry_sha256']:
        raise ValueError('Final entry changed')

    path = ROOT / selection['release']
    if sha(path) != selection['release_sha256']:
        raise ValueError('Final registration changed')
    release = read(path)
    if (release['selected_version'] != selection['selected_version']
            or release['underlying_policy'] != selection['policy_revision']
            or release['policy_variant'] != selection['policy_variant']
            or release['runtime_source_manifest_sha256'] != selection['source_manifest_sha256']):
        raise ValueError('Final policy binding differs')

    for key in ('runtime_entry', 'runtime_release', 'runtime_source_manifest', 'runtime_test_manifest',
                'sim62_entry', 'three_goal_adapter'):
        if sha(ROOT / release[key]) != release[key + '_sha256']:
            raise ValueError('Frozen final dependency changed: ' + key)
    for relative, digest in release['integration_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Frozen final integration changed: ' + relative)
    for name, key in (('candidate_release.json', 'runtime_release'),
                      ('source_sha256.json', 'runtime_source_manifest'),
                      ('expected_test_cases.json', 'runtime_test_manifest')):
        if sha(path.with_name(name)) != release[key + '_sha256']:
            raise ValueError('Final release snapshot differs: ' + name)

    engineering = release['engineering']
    gate_path = ROOT / engineering['receipt']
    if sha(gate_path) != engineering['sha256']:
        raise ValueError('Final engineering receipt changed')
    if sha(gate_path.with_name('engineering_tests.xml')) != engineering['xml_sha256']:
        raise ValueError('Final engineering test results changed')
    receipt = read(gate_path)
    if not (receipt['all_checks_passed'] and receipt['all_tests_executed']
            and receipt['passed'] == receipt['total'] == engineering['passed'] == engineering['total']
            and receipt['source_sha256'] == read(ROOT / release['runtime_source_manifest'])):
        raise ValueError('Complete matching engineering checks required')

    module = load_module('frozen_rgbd_v4_final_runtime', ROOT / release['runtime_entry'])
    manifest, hashes = module.verify()
    if (manifest['policy_revision'] != release['underlying_policy']
            or manifest['policy_variant'] != release['policy_variant']
            or len(hashes) != release['source_files']
            or path.with_name('source').resolve(strict=True) != (module.RELEASE / 'source').resolve(strict=True)):
        raise ValueError('Final runtime differs from its registration')
    return release, module


def final_plan(release, case_ids, original_case12):
    simulation = release['simulation']
    selected_case = simulation['continuous_case']
    chain_enabled = case_ids == [selected_case] and not original_case12
    return dict(selected_version=release['selected_version'], policy_variant=release['policy_variant'],
                acceptance_basis='practical_success', semantic_prompt_override=simulation['semantic_prompt_override'],
                continuous_trial=simulation['continuous_trial'] if chain_enabled else None)


def prepare_final(output, case_ids=None, *, original_case12=False, verified=None):
    release, candidate = verified or verified_entry()
    if original_case12 and case_ids != [release['simulation']['continuous_case']]:
        raise ValueError('--original-case12 requires preparing case12 alone')
    plan = final_plan(release, case_ids, original_case12)
    return candidate.load_compat('prepare').prepare_output(
        output, case_ids, candidate, ROOT / release['engineering']['receipt'], final_plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['verify', 'prepare', 'native'], default='verify')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--case-id', action='append')
    parser.add_argument('--original-case12', action='store_true')
    parser.add_argument('--gate-receipt', type=Path)
    args, native_args = parser.parse_known_args()
    if native_args and args.mode != 'native':
        parser.error('unrecognized arguments: ' + ' '.join(native_args))
    if args.mode != 'verify' and args.output is None:
        parser.error('--output required')
    if args.mode != 'prepare' and (args.case_id or args.original_case12):
        parser.error('--case-id and --original-case12 are preparation options')

    release, entry = verified_entry()
    if args.gate_receipt and sha(args.gate_receipt) != release['engineering']['sha256']:
        parser.error('--gate-receipt must match the frozen release receipt')
    if args.mode == 'verify':
        result = dict(selected_version=release['selected_version'], policy_revision=release['underlying_policy'],
                      policy_variant=release['policy_variant'], frozen_source_files=release['source_files'],
                      engineering_passed=release['engineering']['passed'], engineering_total=release['engineering']['total'],
                      navigation_completed_results=release['navigation']['completed_results'],
                      navigation_practical_passed=release['navigation']['practical_success'],
                      source_verified=True, native_actuation_started=False, model_calls=0,
                      real_time_accepted=False, hardware_accepted=False)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.mode == 'prepare':
        prepare_final(args.output, args.case_id, original_case12=args.original_case12, verified=(release, entry))
    else:
        os.execv(sys.executable, [sys.executable, str(ROOT / release['sim62_entry']),
                                 '--output', str(args.output.resolve()), *native_args])


if __name__ == '__main__':
    main()
