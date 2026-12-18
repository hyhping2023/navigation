"""Explicit recovery candidate; no default/released profile is changed."""
import argparse
from pathlib import Path
from run_nav3d_development import (ROOT,prepare,native,audit,read,write,
    SYNC_SINK_SCOPE)
CASES=('door_cold_start_09','station_transfer_continuous_session_09')

REVISION='rgbd-v2-staged-recovery-dev-v11'
PROFILE=ROOT/'depth_method/config/femto_depth_v2_staged_recovery_v11.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',default='0,1');p.add_argument('--semantic-gpu',type=int,default=6)
    p.add_argument('--validation-scope',choices=['all_checks',SYNC_SINK_SCOPE],default='all_checks')
    p.add_argument('--authorization-receipt',type=Path)
    a=p.parse_args();out=a.output.resolve()
    if a.mode=='prepare':
        if read(PROFILE)['revision']!=REVISION:raise ValueError('Profile revision mismatch')
        prepare(out,list(CASES),120.,PROFILE,register_experiment=False,
            validation_scope=a.validation_scope,functional_authorization=a.authorization_receipt)
        record=read(out/'experiment.json');record.update(entry='depth_method/scripts/run_depth_v2_serialized_precision.py',
            baseline='rgbd-v2-staged-recovery-dev-v10',scope='two_original_sink_cases_serialized_committed_precision_reference',
            free_evidence_rule_changed=False,obstacle_height_rule_changed=False,
            original_speed_and_score_preserved=True,automatic_retry=False,qualified_geometry_maximum_original_age_s=45.,original_15s_profiles_preserved=True)
        write(out/'experiment.json',record)
    elif a.mode=='native':native(out,[int(g) for g in a.gpus.split(',')],a.semantic_gpu)
    else:audit(out)


if __name__=='__main__':main()
