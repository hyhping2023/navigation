"""Prepare, inspect or execute a semantic-memory job on the frozen v4 final motion stack."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from run_v4final import ROOT, load_module, prepare_final, read, sha, verified_entry

VERSION = 'rgbd-v5-semantic-memory'
BASE_RELEASE = 'ac21caf4758971306b3ad05d1609f265d165fded698ec29ad3e5b45ab58af085'
PACKAGE = ROOT / 'depth_method/rgbd_v5'


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def package_hashes(package):
    return {p.name: sha(p) for p in sorted(package.iterdir()) if p.suffix in {'.py', '.json'}}


def base():
    if sha(ROOT / 'depth_method/releases/rgbd-v4final/release_selection.json') != BASE_RELEASE:
        raise ValueError('This v5 revision requires the registered v38 guarded-offset final release')
    return verified_entry()


def prepare(output, case, goals):
    verified = base()
    if goals and (case != 'kitchen20_12' or goals[:2] != ['board', 'sink']
                  or any(label not in {'board', 'sink', 'fridge'} for label in goals)):
        raise ValueError('Custom continuous jobs start with the registered case12 board and sink')
    prepare_final(output, [case], verified=verified)
    package = output / 'frozen_source/depth_method/rgbd_v5'
    shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns('__pycache__'))
    binding = dict(version=VERSION, parent_release_sha256=BASE_RELEASE, files=package_hashes(package),
                   launcher_sha256=sha(Path(__file__)))
    write(output / 'v5_binding.json', binding)
    plan = read(output / 'experiment_plan.json')
    if case == 'kitchen20_12':
        labels = goals or ['board', 'sink', 'board']
        chain = dict(goals=labels, first_two_budget_s=240, extra_goal_budget_s=120,
                     maximum_total_s=240+120*(len(labels)-2))
    else:
        chain = None
    plan.update(selected_version=VERSION, continuous_trial=chain, parent_engineering_only=True)
    write(output / 'experiment_plan.json', plan)
    for folder in (output / 'runs' / case, output / 'preflight'):
        path = folder / 'run_config.json'
        job = read(path)
        job.update(navigation_version=VERSION, continuous_trial=chain)
        write(path, job)


def check_binding(evaluation):
    binding = read(evaluation / 'v5_binding.json')
    package = evaluation / 'frozen_source/depth_method/rgbd_v5'
    if (binding['version'] != VERSION or binding['parent_release_sha256'] != BASE_RELEASE
            or binding['launcher_sha256'] != sha(Path(__file__))
            or package_hashes(package) != binding['files']):
        raise ValueError('V5 runtime sources differ from the prepared job')
    return package


def native(output, extra, check):
    release, candidate = base()
    job = read(output / 'run_config.json')
    evaluation = Path(job['policy_root']).resolve().parent.parent
    check_binding(evaluation)
    plan = read(evaluation / 'experiment_plan.json')
    trial = load_module('v5_parent_dispatch', ROOT / release['three_goal_adapter'])
    adapter, _ = trial.configure_adapter(candidate)
    parent_adapt = adapter.adapted_source

    def validate(config):
        receipt = adapter.validate_job(config, candidate)
        if (config.get('navigation_version') != VERSION or plan['selected_version'] != VERSION
                or config.get('continuous_trial') != plan['continuous_trial']
                or config['fridge_prompt_override'] != trial.FRIDGE_PROMPT
                or config['policy_variant'] != trial.POLICY_VARIANT):
            raise ValueError('V5 job differs from its registered plan')
        return dict(receipt, navigation_version=VERSION, engineering_scope='frozen_v4_parent',
                    continuous_trial=config['continuous_trial'])

    def adapt(source, preflight):
        chain = job['continuous_trial']
        code = parent_adapt(source, preflight or chain is None)
        code = trial.replace_once(code, 'FemtoPolicy=NavigationPolicy',
                                  'from rgbd_v5.policy import MemoryNavigationPolicy as FemtoPolicy')
        code = trial.replace_once(code, 'from femto_dev.inference import FileSemanticDetector',
                                  'from rgbd_v5.transport import FileSemanticDetector')
        code = trial.replace_once(code, "        write('result.json',result);",
                                  "        result['navigation_version']=job['navigation_version']\n        write('result.json',result);")
        if chain is not None and not preflight:
            code = trial.replace_once(code, "if next_goal=='fridge':", 'if goal_index>=2:')
            code = trial.replace_once(code, "chain['fridge_budget_s']", "chain['extra_goal_budget_s']")
        return code

    adapter.adapted_source = adapt
    if check:
        receipt = validate(job)
        source = Path(job['policy_root']) / 'scripts/run_femto_nav3d_native.py'
        compile(adapt(source.read_text(), job.get('preflight_only', False)), str(source), 'exec')
        print(json.dumps(receipt, indent=2))
    else:
        sys.argv = [sys.argv[0], '--output', str(output), *extra]
        adapter.main(job_validator=validate)


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('verify', 'prepare', 'check', 'native', 'worker'), default='verify')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--case-id', default='kitchen20_12')
    parser.add_argument('--goals', nargs='+')
    parser.add_argument('--gpu', type=int, default=0)
    args, extra = parser.parse_known_args()
    if extra and args.mode != 'native':
        parser.error('unexpected arguments: ' + ' '.join(extra))
    if args.mode == 'verify':
        release, _ = base()
        print(json.dumps(dict(version=VERSION, parent=release['policy_variant'], files=package_hashes(PACKAGE)), indent=2))
        return
    if args.output is None:
        parser.error('--output required')
    output = args.output.resolve()
    if args.mode == 'prepare':
        prepare(output, args.case_id, args.goals)
    elif args.mode == 'worker':
        base()
        package = check_binding(output)
        os.execv(sys.executable, [sys.executable, str(package / 'worker.py'), '--round', str(output / 'runs'),
                                 '--gpu', str(args.gpu), '--context-surfaces', '--config-per-case'])
    else:
        native(output, extra, args.mode == 'check')


if __name__ == '__main__':
    main()
