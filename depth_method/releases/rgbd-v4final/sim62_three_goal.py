"""Run the registered case12 and dispatch one extra category on successful sink arrival."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v38-guarded-offset'
GOALS = ['board', 'sink', 'fridge']
CHAIN = dict(goals=GOALS, first_two_budget_s=240, fridge_budget_s=120, maximum_total_s=360)
FRIDGE_PROMPT = 'white mini fridge'
POLICY_VARIANT = 'guarded_fridge_offset'


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f'Unexpected runner boundary: {original}')
    return source.replace(original, replacement, 1)


def extend_runner(source):
    original = source
    setup = "    def write(name,data):(out/name).write_text"
    source = replace_once(source, setup, """    chain=job['continuous_trial']
    goals=chain['goals']
    goal_index=0
    deadline=float(chain['first_two_budget_s'])
    handovers=[]
""" + setup)
    duration = "job['duration_s']"
    assert source.count(duration) == 2
    source = source.replace(duration, "chain['maximum_total_s']")
    clock = "                t=tick/30;p,q,angle,v,w=state();"
    source = replace_once(source, clock, """                t=tick/30
                if t>deadline:
                    t=(tick-1)/30
                    break
                p,q,angle,v,w=state();""")
    condition = ("                    if result['terminal'] and result['status']=='arrived_rgbd_confirmed'"
                 " and case.get('warmup_category') and policy.leg==0:")
    source = replace_once(source, condition,
        "                    if result['terminal'] and result['status']=='arrived_rgbd_confirmed' and goal_index+1<len(goals):"
        "\n                        if policy.category!=goals[goal_index]:raise RuntimeError('Unexpected completed goal')")
    start = source.index("                        write('continuous_handover_eval_only.json'")
    end = source.index("                    if result['terminal']:outcome=result['status'];break", start)
    old = source[start:end]
    assert old.count('policy.set_goal(')==1
    source = source[:start] + """                        next_goal=goals[goal_index+1]
                        transfer=dict(source=policy.category,target=next_goal,arrival_s=t,sequence=frames-1,
                            source_evaluation=evaluation,teleport=False,new_start_prior_added=False,
                            original_prior_anchor_retained=True,GT_metric_not_input_to_policy=True)
                        try:
                            policy.set_goal(next_goal)
                        except ValueError as error:
                            transfer.update(dispatched=False,reason=str(error))
                            handovers.append(transfer)
                            write('continuous_handovers_eval_only.json',handovers)
                            outcome='goal_handover_rejected'
                            break
                        goal_index+=1
                        if next_goal=='fridge':
                            deadline=t+float(chain['fridge_budget_s'])
                        transfer.update(dispatched=True,deadline_s=deadline)
                        handovers.append(transfer)
                        write('continuous_handovers_eval_only.json',handovers)
                        receiver=FemtoReceiver(config,policy.epoch)
                        last_status=None;stage2_since=None;result=dict(result,terminal=False)
""" + source[end:]
    # Retain the station evaluator and require all scheduled source stops for the aggregate.
    source = replace_once(source,
        "        final_score=score_surface([*ep[:2],ey],definitions[case['target']],",
        "        final_score=score_surface([*ep[:2],ey],definitions[goals[-1]],")
    source = replace_once(source, "        if policy.category!=case['target']:",
                          "        if policy.category!=goals[-1] or goal_index!=len(goals)-1:")
    source = replace_once(source,
        "        write('scoring_eval_only.json',task_score(final_score,leg_results,bool(case.get('warmup_category'))))",
        """        overall=task_score(final_score,leg_results,True)
        completed=[leg['category'] for leg in leg_results]
        source_complete=completed==goals[:-1]
        overall.update(source_completed=source_complete,planned_goal_sequence=goals,
            completed_source_sequence=completed,final_goal_reached=bool(
                outcome=='arrived_rgbd_confirmed' and goal_index==len(goals)-1 and policy.category==goals[-1]))
        overall['practical_success']=bool(source_complete and overall['practical_success'])
        overall['strict_success']=bool(source_complete and overall['strict_success'])
        write('scoring_eval_only.json',overall)""")
    source = replace_once(source,
        "            v4_final=score_v4([*ep[:2],ey],case['target'],v4_bounds[case['target']],v4_workareas[case['target']],config,outcome,contacts)",
        "            v4_final=score_v4([*ep[:2],ey],goals[-1],v4_bounds[goals[-1]],v4_workareas[goals[-1]],config,outcome,contacts)")
    source = replace_once(source, "            v4_complete=not case.get('warmup_category') or bool(v4_leg_scores)",
                          "            v4_complete=len(v4_leg_scores)==len(goals)-1")
    source = replace_once(source, "v4_complete and policy.category==case['target']", "v4_complete and policy.category==goals[-1]")
    source = replace_once(source, "        write('result.json',result);", """        result.update(planned_goal_sequence=goals,active_goal=policy.category,
            dispatched_goal_index=goal_index,handovers=handovers)
        write('result.json',result);""")
    assert original != source
    return source


def load_candidate():
    spec = importlib.util.spec_from_file_location('three_goal_candidate', CANDIDATE / 'run.py')
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    spec.loader.exec_module(candidate)
    return candidate


def configure_adapter(candidate):
    adapter = candidate.load_compat('entry')
    original_adapt = adapter.adapted_source

    def adapt(source, preflight):
        result = original_adapt(source, preflight)
        load = '        config=load_job_navigation_config(root,job)'
        result = replace_once(result, load, load + """
        experiment=config['development']['stage2_navigation']['semantic_experiment']
        target_prompts=experiment['target_prompts']
        assert experiment['enabled'] and 'fridge' not in target_prompts
        assert config['perception']['threshold']==.45 and config['perception']['min_mask_pixels']==80
        target_prompts['fridge']=[job['fridge_prompt_override']]
        write('semantic_prompt_override.json',dict(category='fridge', before=['refrigerator','mini fridge'],
            after=target_prompts['fridge'],threshold=config['perception']['threshold'],
            min_mask_pixels=config['perception']['min_mask_pixels']))""")
        return result if preflight else extend_runner(result)

    adapter.adapted_source = adapt

    def validate(job):
        receipt = adapter.validate_job(job, candidate)
        assert job['case_id'] == 'kitchen20_12' and job['scope'] == 'navigation'
        assert job['duration_s'] == CHAIN['first_two_budget_s'] and job['continuous_trial'] == CHAIN
        assert job['renderer'] == 'isaacsim_rtx'
        assert job['fridge_prompt_override'] == FRIDGE_PROMPT
        assert job['policy_variant'] == POLICY_VARIANT
        assert json.loads((candidate.RELEASE / 'release.json').read_text())['policy_variant'] == POLICY_VARIANT
        selected = json.loads(Path(job['cases']).read_text())['cases']
        assert len(selected) == 1 and [selected[0]['warmup_category'], selected[0]['target']] == GOALS[:2]
        return dict(receipt, continuous_trial=CHAIN, acceptance_basis='practical_success',
                    policy_variant=POLICY_VARIANT,
                    semantic_prompt_override={'fridge': [FRIDGE_PROMPT]},
                    goal_dispatch_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    policy_classes_modified=False)

    return adapter, validate


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    adapter, validate = configure_adapter(load_candidate())
    if sys.argv[1:2] == ['--check-output']:
        folder = Path(sys.argv[2]).resolve()
        job = json.loads((folder / 'run_config.json').read_text())
        receipt = validate(job)
        source = Path(job['policy_root']) / 'scripts/run_femto_nav3d_native.py'
        adapted = adapter.adapted_source(source.read_text(), False)
        compile(adapted, str(source), 'exec')
        print(json.dumps(receipt))
    else:
        adapter.main(job_validator=validate)
