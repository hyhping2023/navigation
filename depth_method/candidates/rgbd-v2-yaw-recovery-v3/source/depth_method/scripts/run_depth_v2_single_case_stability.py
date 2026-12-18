"""One target-reliable case, three predeclared trials of a fixed explicit policy."""
import argparse
from pathlib import Path
from run_nav3d_development import (ROOT,prepare,native,read,write,SYNC_DOOR_STABILITY_SCOPE)

PROFILE=ROOT/'depth_method/config/femto_depth_v2_staged_recovery_v14.json'
REVISION='rgbd-v2-staged-recovery-dev-v14'
CASE='door_cold_start_09'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--semantic-gpu',type=int,default=6)
    p.add_argument('--authorization-receipt',type=Path)
    p.add_argument('--revision',choices=['v14','v15','v16','v17','v18'],default='v14')
    a=p.parse_args();out=a.output.resolve()
    profile=PROFILE if a.revision=='v14' else PROFILE.with_name('femto_depth_v2_staged_recovery_'+a.revision+'.json')
    revision='rgbd-v2-staged-recovery-dev-'+a.revision
    if a.mode=='prepare':
        if read(profile)['revision']!=revision:raise ValueError('Policy revision mismatch')
        prepare(out,[CASE],120.,profile,register_experiment=False,
            validation_scope=SYNC_DOOR_STABILITY_SCOPE,functional_authorization=a.authorization_receipt)
        record=read(out/'experiment.json');authorization=read(out/'validation_authorization.json')
        record.update(entry='depth_method/scripts/run_depth_v2_single_case_stability.py',
            scope='one_known_target_reliable_case_predeclared_stability',
            predeclared_trials=3,trial_index=authorization['trial_index'],
            policy_parameters_changed=a.revision!='v14',original_speed_and_score_preserved=True,
            automatic_retry=False,new_navigation_acceptance=False)
        write(out/'experiment.json',record)
    else:
        record=read(out/'experiment.json')
        if (record['revision']!=revision or record['cases']!=[CASE] or
                record['validation_scope']!=SYNC_DOOR_STABILITY_SCOPE):
            raise ValueError('Only the declared single-case stability contract may execute')
        native(out,[a.gpu],a.semantic_gpu)


if __name__=='__main__':main()
