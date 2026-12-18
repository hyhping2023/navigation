"""Run a prepared RGB-D final job with Isaac Lab 3 and Isaac Sim 6.2."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from run_v4final import ROOT, load_module, read, verified_entry


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--check-output', type=Path)
    args, remaining = parser.parse_known_args()
    if args.check_output and remaining:
        parser.error('unrecognized arguments: ' + ' '.join(remaining))

    release, candidate = verified_entry()
    simulation = release['simulation']
    trial = load_module('frozen_final_three_goal_adapter', ROOT / release['three_goal_adapter'])
    prompt = simulation['semantic_prompt_override']['fridge'][0]
    if (trial.CHAIN != simulation['continuous_trial'] or trial.FRIDGE_PROMPT != prompt
            or trial.POLICY_VARIANT != release['policy_variant']):
        raise ValueError('Final dispatch registration differs')

    output = (args.output or args.check_output).resolve()
    job = read(output / 'run_config.json')
    evaluation = Path(job['policy_root']).resolve().parent.parent
    plan = read(evaluation / 'experiment_plan.json')
    chain = plan['continuous_trial'] if job['case_id'] == simulation['continuous_case'] else None
    if chain is not None and chain != trial.CHAIN:
        raise ValueError('Final continuous task changed')
    adapter, validate_chain = trial.configure_adapter(candidate)
    if chain is None:
        adapt = adapter.adapted_source
        # The pinned adapter uses this argument to suppress extra goal dispatch.
        # Native sensor preflight is controlled separately by the job.
        adapter.adapted_source = lambda source, preflight: adapt(source, True)

    def validate(config):
        if (plan['selected_version'] != release['selected_version']
                or plan['policy_variant'] != release['policy_variant']
                or plan['semantic_prompt_override'] != simulation['semantic_prompt_override']
                or config['policy_variant'] != release['policy_variant']
                or config['fridge_prompt_override'] != prompt
                or config.get('continuous_trial') != chain or config['scope'] != 'navigation'):
            raise ValueError('Final job does not match the frozen configuration')
        receipt = validate_chain(config) if chain is not None else adapter.validate_job(config, candidate)
        return dict(receipt, selected_version=release['selected_version'], policy_variant=release['policy_variant'],
                    semantic_prompt_override=simulation['semantic_prompt_override'], continuous_trial=chain)

    if args.check_output:
        receipt = validate(job)
        source = Path(job['policy_root']) / 'scripts/run_femto_nav3d_native.py'
        adapted = adapter.adapted_source(source.read_text(), job.get('preflight_only', False))
        compile(adapted, str(source), 'exec')
        print(json.dumps(dict(receipt, adapted_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
                              native_actuation_started=False, model_calls=0), ensure_ascii=False, indent=2))
    else:
        adapter.main(job_validator=validate)


if __name__ == '__main__':
    main()
