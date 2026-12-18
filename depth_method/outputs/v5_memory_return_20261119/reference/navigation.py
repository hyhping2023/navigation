"""Frozen v4 control and perception with the same extra case12 destination and budget as v5."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'depth_method/scripts'))
from run_v4final import verified_entry,load_module,read
release,candidate=verified_entry()
trial=load_module('reference_dispatch', ROOT/release['three_goal_adapter'])
adapter,_=trial.configure_adapter(candidate)
base=adapter.adapted_source


def adapt(source,preflight):
    code=base(source,preflight)
    if not preflight:
        code=trial.replace_once(code,"if next_goal=='fridge':","if goal_index>=2:")
    return code


def validate(job):
    receipt=adapter.validate_job(job,candidate)
    expected=dict(trial.CHAIN,goals=['board','sink','board'])
    assert job['continuous_trial']==expected and job['renderer']=='isaacsim_rtx'
    assert job['fridge_prompt_override']==trial.FRIDGE_PROMPT
    assert job['policy_variant']==trial.POLICY_VARIANT and job['case_id']=='kitchen20_12'
    return dict(receipt, continuous_trial=expected, experimental_dispatch='return_to_board')


adapter.adapted_source=adapt
adapter.main(job_validator=validate)
