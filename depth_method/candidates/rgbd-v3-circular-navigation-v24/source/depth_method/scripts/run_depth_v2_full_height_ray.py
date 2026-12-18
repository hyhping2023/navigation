"""Explicit full-height measured-ray candidate; independent of released defaults."""
import argparse
import json
from pathlib import Path
from run_nav3d_development import ROOT,prepare,native,audit

REVISION='rgbd-v2-full-height-ray-map-dev-v2'
PROFILE=ROOT/'depth_method/config/femto_depth_v2_full_height_ray_v2.json'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',default='door_cold_start_05,station_transfer_continuous_session_01')
    p.add_argument('--duration',type=float,default=120.)
    p.add_argument('--gpus',default='0,1');p.add_argument('--semantic-gpu',type=int,default=6)
    p.add_argument('--validation-scope',choices=['all_checks','sync_ray_two_cases'],default='all_checks')
    p.add_argument('--authorization-receipt',type=Path)
    a=p.parse_args();out=a.output.resolve()
    if a.mode=='prepare':
        if json.loads(PROFILE.read_text())['revision']!=REVISION:raise ValueError('Profile revision mismatch')
        names=a.cases.split(',')
        if any(not n or Path(n).name!=n for n in names):raise ValueError('Case names required')
        prepare(out,names,a.duration,PROFILE,register_experiment=False,
            validation_scope=a.validation_scope,functional_authorization=a.authorization_receipt)
        record=json.loads((out/'experiment.json').read_text())
        record.update(entry='depth_method/scripts/run_depth_v2_full_height_ray.py',
            baseline='rgbd-v2-full-height-single-map-dev-v1',scope='full_height_ray_column_two_old_failure_regressions',
            free_evidence_rule_changed=True,obstacle_height_rule_changed=True,live_semantic_inference_required=True,
            nominal_full_height_obstacles_checked=True,full_volume_free_proof=False,measurement_uncertainty_certified=False,
            body_bounds_m=json.loads(PROFILE.read_text())['depth_v2']['full_height_map']['body_bounds_m'],
            hardware_connected=False,auto_policy_retries=0)
        (out/'experiment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    else:
        if json.loads((out/'experiment.json').read_text())['revision']!=REVISION:raise ValueError('Prepared candidate required')
        if a.mode=='native':native(out,[int(x) for x in a.gpus.split(',')],a.semantic_gpu)
        else:audit(out)

if __name__=='__main__':main()
