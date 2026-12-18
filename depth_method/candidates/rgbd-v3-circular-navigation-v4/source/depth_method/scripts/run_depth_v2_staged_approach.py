"""Explicit staged approach candidate; released/default profiles stay unchanged."""
import argparse
from pathlib import Path
from run_nav3d_development import (ROOT,prepare,native,audit,read,write,
    SYNC_STAGED_BATCH_SCOPE,SYNC_STAGED_BATCH_CASES)

REVISION='rgbd-v2-staged-approach-dev-v2'
PROFILE=ROOT/'depth_method/config/femto_depth_v2_staged_approach_v2.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',default='door_cold_start_05,station_transfer_continuous_session_01')
    p.add_argument('--gpus',default='0,1');p.add_argument('--semantic-gpu',type=int,default=6)
    p.add_argument('--validation-scope',choices=['all_checks','sync_ray_two_cases',SYNC_STAGED_BATCH_SCOPE],default='all_checks')
    p.add_argument('--authorization-receipt',type=Path)
    a=p.parse_args();out=a.output.resolve()
    if a.mode=='prepare':
        if read(PROFILE)['revision']!=REVISION:raise ValueError('Profile revision mismatch')
        names=a.cases.split(',')
        allowed=(SYNC_STAGED_BATCH_CASES if a.validation_scope==SYNC_STAGED_BATCH_SCOPE else
                 ('door_cold_start_05','station_transfer_continuous_session_01'))
        if (not names or len(set(names))!=len(names) or
                any(n not in allowed for n in names)):
            raise ValueError('Case outside the selected explicit evaluation scope')
        prepare(out,names,120.,PROFILE,
            register_experiment=False,validation_scope=a.validation_scope,functional_authorization=a.authorization_receipt)
        record=read(out/'experiment.json');record.update(entry='depth_method/scripts/run_depth_v2_staged_approach.py',
            baseline='rgbd-v2-full-height-ray-map-dev-v2',
            scope=('eight_original_cases_staged_v2_coverage' if a.validation_scope==SYNC_STAGED_BATCH_SCOPE
                   else 'two_old_cases_identity_and_staged_approach'),
            free_evidence_rule_changed=False,obstacle_height_rule_changed=False,
            nominal_full_height_obstacles_checked=True,full_volume_free_proof=False,
            live_semantic_inference_required=True,hardware_connected=False)
        write(out/'experiment.json',record)
    else:
        if read(out/'experiment.json')['revision']!=REVISION:raise ValueError('Prepared candidate required')
        if a.mode=='native':native(out,[int(x) for x in a.gpus.split(',')],a.semantic_gpu)
        else:audit(out)


if __name__=='__main__':main()
