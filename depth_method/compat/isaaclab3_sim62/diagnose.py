"""Summarize observed policy failures without counterfactual success claims."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    cases=[]
    for folder in sorted((out/'runs').glob('kitchen20_*')):
        if not(folder/'result.json').exists():continue
        result=json.loads((folder/'result.json').read_text());rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
        semantics=defaultdict(lambda:dict(calls=0,target_positive=0))
        for receipt in (folder/'inference').glob('*.receipt.json'):
            row=json.loads(receipt.read_text());s=semantics[row['category']];s['calls']+=1;s['target_positive']+=int(row['targets']>0)
        last=rows[-1];v=last['v4'];commands=np.asarray([r['command_vw'] for r in rows]);states=np.load(folder/'states_eval_only.npy')
        timings={}
        for key in sorted(set(k for row in rows for k in row.get('computation_timings_s',{}))):
            values=[row['computation_timings_s'][key] for row in rows if key in row.get('computation_timings_s',{})]
            timings[key]=dict(median_ms=float(np.median(values)*1000),p95_ms=float(np.percentile(values,95)*1000))
        cases.append(dict(case=folder.name,outcome=result['outcome'],sim_seconds=result['sim_seconds'],
            stage_status_counts=dict(Counter(row['status'] for row in rows)),semantic_by_requested_category=dict(semantics),
            nonzero_linear_command_frames=int((abs(commands[:,0])>1e-9).sum()),
            travelled_evaluator_path_m=float(np.linalg.norm(np.diff(states[:,1:3],axis=0),axis=1).sum()),
            tracking_failed_frames=sum(not row['tracking']['tracked'] for row in rows),
            final_recovery=v.get('recovery'),final_edge=v.get('workarea_edge'),final_live_target=v.get('live_target'),
            source_completed=bool(result['leg_results']),leg_results=result['leg_results'],computation_timings=timings,
            causal_root_cause_proved=False,counterfactual_or_new_navigation_executed=False))
    observations=[
        dict(cases=['kitchen20_01','kitchen20_06','kitchen20_09','kitchen20_10'],
            finding='Fridge-first cases terminate after bounded reobservation / recovery; target-positive SAM requests exist and tracking remains valid.',
            logged_reason='v4_no_reachable_facing_region -> v4_recovery_budget_exhausted',
            implication='Cannot attribute these failures to an absent detector response or relocalization loss.',
            unverified_hypothesis='The retained early edge and facing-region selection may be too restrictive; no counterfactual action replay was executed.'),
        dict(cases=['kitchen20_08'],finding='120-second timeout with repeated facing transit and staging orientation; target-positive observations exist.',
            logged_reason='v4_staging_observation_unavailable; target later behind camera; edge reference not validated.',
            implication='The observation / staging / recovery loop remains a policy long-tail case; it is not evidence that SAM never saw the sink.'),
    ]
    (out/'policy_diagnosis.json').write_text(json.dumps(dict(cases=cases,observations=observations,
        scope='Observed facts from this frozen static-scene batch; no disturbance robustness or learned-policy performance claim'),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(cases=len(cases),facts_only=True)))


if __name__=='__main__':main()
