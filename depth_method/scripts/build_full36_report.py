"""One offline HTML with 36 videos and estimated-target 2D/3D map views."""
import base64
from collections import Counter
import json
from pathlib import Path
import math

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1'
ROUND=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1'
OUT=ROOT/'depth_method/outputs/femto_full36_review_20261029_v1'


def main():
    from conservatize_full36_html_grids import patch_ready
    assert patch_ready()==36
    manifest=json.loads((PRE/'setup_manifest.json').read_text());rows=[];groups={}
    for setup in manifest['cases']:
        media=OUT/'media'/setup['id'];row=json.loads((media/'media.json').read_text())
        evaluation=json.loads((ROUND/setup['id']/'scoring_eval_only.json').read_text())
        audit=json.loads((PRE/'leases'/(setup['id']+'.json')).read_text())
        row.update(group=setup['group'],requested_target=setup['target'],source_station=setup.get('warmup_category'),
            initial_xy=setup['start_xy'],initial_yaw_rad=setup['start_yaw'],
            eval_reference_distance_m=evaluation['GT_position_error_m'],
            lease_replay_passed=audit['passed'],lease_replay_rejections=len(audit['rejected_commands']))
        rows.append(row);groups.setdefault(setup['group'],[]).append(row)
    strict=sum(c['strict']for c in rows);practical=sum(c['practical']for c in rows)
    scores={k:dict(cases=len(v),strict=sum(c['strict']for c in v),practical=sum(c['practical']for c in v),
        observed=sum(c['any_target_observed']for c in v),stage3=sum(c['stage3']for c in v))for k,v in groups.items()}
    weighted_strict=sum(manifest['group_weights'][k]*v['strict']/v['cases']for k,v in scores.items())
    weighted_practical=sum(manifest['group_weights'][k]*v['practical']/v['cases']for k,v in scores.items())
    summary=dict(scope='all_36_original_task_units_under_new_frozen_close_v3_protocol; development_not_independent_heldout',
        completed=len(rows),strict=strict,practical=practical,groups=scores,
        weighted_strict=weighted_strict,weighted_practical=weighted_practical,
        collisions=sum(c['contacts']>0 or c['outcome']=='collision'for c in rows),model_calls=sum(c['model_calls']for c in rows),
        any_estimated_target_cases=sum(c['any_target_observed']for c in rows),
        final_estimated_target_cases=sum(c['target_observed']for c in rows),
        startup_handovers=sum(c['handover_s'] is not None for c in rows),
        outcome_counts=dict(Counter(c['outcome'] for c in rows)),
        continuous_source_arrivals=sum(bool(c['leg_results'])for c in rows if c['source_station']),
        continuous_target_legs_executed=sum(bool(c['leg_results'])for c in rows if c['source_station']),
        unchanged_original_starts_and_target_order=True,default_releases_changed=False,
        actual_nav_sensors='one_nominal_fixed_RGBD; no_lidar_or_GT_policy_input',cases=rows)
    summary['lease_replay']=dict(cases=len(rows),passed_cases=sum(c['lease_replay_passed']for c in rows),
        rejected_commands=sum(c['lease_replay_rejections']for c in rows),
        nonzero_commands=json.loads((PRE/'lease_batch_receipt.json').read_text())['nonzero_commands'],
        failed_cases=[c['case']for c in rows if not c['lease_replay_passed']])
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    payload=[]
    for c in rows:
        d=dict(c);d['video_b64']=base64.b64encode((OUT/'media'/c['case']/c['video']).read_bytes()).decode()
        image=Path(c['external_view']);d['external_b64']=base64.b64encode(image.read_bytes()).decode()if image.exists()else None
        payload.append(d)
    template=(Path(__file__).with_name('full36_report_template.html')).read_text()
    document=template.replace('__DATA_JSON__',json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    document=document.replace('__SUMMARY_JSON__',json.dumps({k:v for k,v in summary.items()if k!='cases'},ensure_ascii=False,separators=(',',':'),allow_nan=False))
    path=OUT/'Femto_36_Case_Report.html';path.write_text(document)
    print(json.dumps({'report':str(path),'cases':len(rows),'strict':strict,'practical':practical,'bytes':path.stat().st_size}),flush=True)


if __name__=='__main__':main()
