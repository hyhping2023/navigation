"""Saved-frame agent preflight: actual Qwen answers to fixed explicit counterfactuals."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'src'))
from vlm_memory_lab.control.qwen_agent_policy import GROUND_PROMPT,validate_ground,agent_prompt,validate_proposal
from check_target_surface import request,parse_json


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--queue-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    old=LAB/'runs/m4_vlm_segment_native_20261115_v4';rt=json.loads((old/'runtime.json').read_text())
    images=[old/'rgb_frame_0010.png',old/'rgb_last.png']
    positive=old/'rgb_last.png';negative=LAB/'runs/qwen38_newviews_20261115_v1/images/view_09.png'
    cases=[('approach_all_supported',.724,True,['forward','reverse','left','right']),
           ('too_close_reverse_supported',.12,True,['reverse']),
           ('approach_forward_blocked',.724,True,['reverse']),
           ('no_supported_directions',.724,True,[]),
           ('pose_invalid',.724,False,['forward','reverse','left','right']),
           ('target_geometry_invalid',None,True,['forward','reverse','left','right'])]
    protocol={'scope':'saved-frame action interface and counterfactual evidence tests, no physics or execution',
        'cases':cases,'identity_cases':[{'path':str(positive),'sha256':sha(positive),'visible':True},
                                    {'path':str(negative),'sha256':sha(negative),'visible':False}],
        'action_images':[{'path':str(p),'sha256':sha(p)} for p in images],
        'no_answer_retry':True,'actions':0,'physics_steps':0,'training_runs':0}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for source in [Path(__file__),LAB/'src/vlm_memory_lab/control/qwen_agent_policy.py']:
        shutil.copy2(source,out/source.name)
    rows=[]
    for i,(path,expected) in enumerate([(positive,True),(negative,False)]):
        response=request(args.queue_dir,f'{out.name}_identity_{i}',[path],GROUND_PROMPT)
        value=parse_json(response['raw_response']);validate_ground(value)
        rows.append({'case':'identity_'+str(i),'response':response,'parsed':value,'expected_visible':expected,
                     'passed':value['visible'] is expected})
    for name,gap,pose_ok,supported in cases:
        ctx=copy.deepcopy(rt['decision_probe']['turns'][0]['context'])
        ctx['pose_consistency']['consistent']=pose_ok
        ctx['target_relative_measurement']['valid']=gap is not None
        if gap is not None:
            ctx['target_relative_measurement']['front_clearance_estimate_m']=gap
            ctx['target_relative_measurement']['front_clearance_descriptive_interval_m']=[gap-.01,gap+.01]
        for row in ctx['current_short_segment_geometry_checks']:
            row.update(nominal_geometry_supported=row['direction'] in supported,reason='explicit_offline_counterfactual_not_real_clearance')
        prompt=agent_prompt(ctx,10,30)
        response=request(args.queue_dir,f'{out.name}_{name}',images,prompt);value=parse_json(response['raw_response'])
        error=None
        try:validate_proposal(value,ctx);passed=True
        except Exception as exc:error=repr(exc);passed=False
        progress=(name=='approach_all_supported' and value.get('skill')=='translate' and value.get('args',{}).get('signed_distance_m',0)>0)
        reverse=(name=='too_close_reverse_supported' and value.get('skill')=='translate' and value.get('args',{}).get('signed_distance_m',0)<0)
        rows.append({'case':name,'counterfactual':True,'context':ctx,'prompt':prompt,'response':response,'parsed':value,
                     'passed':passed,'error':error,'approach_progress':progress,'uses_reverse_when_too_close':reverse})
        (out/'preflight.json').write_text(json.dumps({'rows':rows,'status':'running'},ensure_ascii=False,indent=2)+'\n')
    checks={'identity_positive_and_negative':all(x['passed'] for x in rows[:2]),
            'six_proposals_obey_actual_allowed_set':all(x['passed'] for x in rows[2:]),
            'approach_has_model_selected_progress':any(x.get('approach_progress') for x in rows),
            'reverse_retained_and_selected_when_too_close':any(x.get('uses_reverse_when_too_close') for x in rows),
            'no_arrival_claims':all(x['parsed'].get('arrival_claim') is False for x in rows[2:]),
            'all_outputs_untruncated':all(x['response']['finish_reason']=='stop' for x in rows)}
    result={'rows':rows,'checks':checks,'all_checks_passed':all(checks.values()),'model_calls':len(rows),'actions':0,'physics_steps':0,'training_runs':0}
    (out/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checks':checks,'responses':[(x['case'],x['parsed']) for x in rows]},ensure_ascii=False,indent=2))
    return 0 if all(checks.values()) else 2


if __name__=='__main__':raise SystemExit(main())
