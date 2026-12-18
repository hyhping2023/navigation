"""Trace the unchanged frozen odometry on archived first-failure observations.

Alternative seeds are offline counterfactuals only, never policy changes,
navigation retries or reclassification of the recorded outcomes.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
FROZEN=ROOT/'depth_method/releases/rgbd-v2final/source'
sys.path[:0]=[str(FROZEN/'depth_method'),str(FROZEN/'our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame,fit_stationary_depth_yaw,depth_surface_samples,MaskedOdometry
from rgbdnav.contracts import base_from_optical,transform


def read(path):return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();out=args.output.resolve();plan=read(out/'experiment_plan.json');records=[]
    for name in plan['cases']:
        folder=out/'runs'/name/'native'/name
        if not (folder/'result.json').exists():continue
        result=read(folder/'result.json');rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        invalid=[i for i,r in enumerate(rows) if not r['tracking']['tracked']]
        first=invalid[0] if invalid else None
        config=read(folder/'derived_config.json');adapter=NativeAdapter(config)
        def frame(index):
            row=rows[index];t=row['observation_time_s']
            return NativeFrame(np.asarray(Image.open(folder/'rgb'/f'{index:06d}.png').convert('RGB')),
                np.load(folder/'depth_f32'/f'{index:06d}.npy'),t,t,t,index)
        record=dict(case=name,outcome=result['outcome'],frames=len(rows),stage2_entered=any(r['stage']==2 for r in rows),
            stage3_entered=any(r['stage']==3 for r in rows),semantic_calls=result['semantic_calls'],
            first_invalid_sequence=first,first_invalid_time_s=rows[first]['observation_time_s'] if first is not None else None,
            tracking_reasons=dict(Counter(r['tracking']['reason'] for r in rows)),status_counts=dict(Counter(r['status'] for r in rows)))
        if first is not None:
            native=frame(first);_,optical,*_=adapter.project(native);points=transform(optical,base_from_optical(config['camera']))
            aligned=adapter.aligned_depth_grid(native)
            odometry=MaskedOdometry(config,adapter);features,_=odometry._features(aligned)
            record.update(first_invalid_valid_depth_points=len(points),first_invalid_RGBD_features=len(features),
                first_invalid_floor_points=int((points[:,2]<.04132136).sum()),
                first_invalid_body_band_points=int(((points[:,2]>=.04132136)&(points[:,2]<=1.035)).sum()))
            previous=[i for i in range(first) if rows[i]['tracking']['tracked']]
            if previous:
                old=previous[-1];a=adapter.aligned_depth_grid(frame(old));b=adapter.aligned_depth_grid(native);trace={}
                def tracer(fr,event,arg):
                    if fr.f_code==fit_stationary_depth_yaw.__code__ and event=='return':
                        local=fr.f_locals
                        trace.update(source_samples=len(local['source']),target_samples=len(local['target']),returned_fit=arg)
                        if 'valid' in local:trace.update(valid_matches=int(local['valid'].sum()),valid_fraction=float(local['valid'].mean()))
                        if 'h' in local:trace['h_per_match']=float(local['h']/max(1,local['valid'].sum()))
                        if 'residual' in local:trace['median_residual_m']=float(local['residual'])
                    return tracer
                sys.settrace(tracer)
                try:fit_stationary_depth_yaw(a.depth_m,b.depth_m,config['camera'],base_from_optical(config['camera']),0.)
                finally:sys.settrace(None)
                trace.update(reference_sequence=old,original_seed_rad=0.,original_minimum_valid_fraction=.25,
                    original_minimum_matches=50,original_maximum_median_residual_m=.015)
                if min(trace['source_samples'],trace['target_samples'])<50:reason='fewer_than_50_vertical_surface_samples'
                elif trace.get('valid_matches',0)<50:reason='fewer_than_50_matches_within_original_residual_window'
                elif trace.get('valid_fraction',0)<.25:reason='valid_correspondence_fraction_below_25_percent'
                elif trace.get('h_per_match',1)<.002:reason='insufficient_yaw_information'
                else:reason='original_frozen_fit_rejected_other_condition'
                trace['identified_rejection']=reason;record['frozen_zero_seed_trace']=trace
                candidates=[]
                states=np.load(folder/'states_eval_only.npy')
                old_index=int(np.argmin(abs(states[:,0]-rows[old]['observation_time_s'])))
                new_index=int(np.argmin(abs(states[:,0]-rows[first]['observation_time_s'])))
                true_delta=float(math.atan2(math.sin(states[new_index,4]-states[old_index,4]),math.cos(states[new_index,4]-states[old_index,4])))
                record['true_yaw_increment_evaluation_only_rad']=true_delta
                for seed in [-.09,-.06,-.03,.03,.06,.09]:
                    fit=fit_stationary_depth_yaw(a.depth_m,b.depth_m,config['camera'],base_from_optical(config['camera']),seed)
                    candidates.append(dict(seed_rad=seed,accepted_by_original_fit=fit is not None,
                        yaw_rad=float(fit[0]) if fit else None,inliers=int(fit[1]) if fit else None,residual_m=float(fit[2]) if fit else None,
                        yaw_error_deg_evaluation_only=math.degrees(abs(math.atan2(math.sin(fit[0]-true_delta),math.cos(fit[0]-true_delta)))) if fit else None))
                record['offline_seed_counterfactual']=candidates
                record['offline_alternative_seed_has_original_threshold_fit']=any(c['accepted_by_original_fit'] for c in candidates)
            else:
                record['initial_reference_never_established']=True
        records.append(record)
        print(json.dumps(dict(case=name,first_invalid_s=record['first_invalid_time_s'],
            reason=record.get('frozen_zero_seed_trace',{}).get('identified_rejection',record['tracking_reasons']),
            alternative_seed_fit=record.get('offline_alternative_seed_has_original_threshold_fit'))),flush=True)
    data=dict(scope='post_execution_archived_RGBD_diagnostics_only',cases=records,navigation_runs=0,model_calls=0,
        thresholds_changed=False,original_scores_unchanged=True,offline_seed_trials_are_not_new_navigation_or_accepted_policy=True)
    (out/'tracking_diagnostics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
