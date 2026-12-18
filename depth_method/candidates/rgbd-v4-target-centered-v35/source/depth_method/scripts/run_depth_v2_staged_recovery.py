"""Explicit recovery candidate; no default/released profile is changed."""
import argparse
from pathlib import Path
from run_nav3d_development import (ROOT,prepare,native,audit,read,write,
    SYNC_RECOVERY_SCOPE,SYNC_RECOVERY_CASES)

REVISION='rgbd-v2-staged-recovery-dev-v1'
PROFILE=ROOT/'depth_method/config/femto_depth_v2_staged_recovery_v1.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',default='0,1');p.add_argument('--semantic-gpu',type=int,default=6)
    p.add_argument('--validation-scope',choices=['all_checks',SYNC_RECOVERY_SCOPE],default='all_checks')
    p.add_argument('--authorization-receipt',type=Path)
    a=p.parse_args();out=a.output.resolve()
    if a.mode=='prepare':
        if read(PROFILE)['revision']!=REVISION:raise ValueError('Profile revision mismatch')
        prepare(out,list(SYNC_RECOVERY_CASES),120.,PROFILE,register_experiment=False,
            validation_scope=a.validation_scope,functional_authorization=a.authorization_receipt)
        record=read(out/'experiment.json');record.update(entry='depth_method/scripts/run_depth_v2_staged_recovery.py',
            baseline='rgbd-v2-staged-approach-dev-v2',scope='five_original_cases_staged_recovery',
            free_evidence_rule_changed=False,obstacle_height_rule_changed=False,
            original_speed_and_score_preserved=True,automatic_retry=False)
        write(out/'experiment.json',record)
    elif a.mode=='native':native(out,[int(g) for g in a.gpus.split(',')],a.semantic_gpu)
    else:audit(out)


if __name__=='__main__':main()
