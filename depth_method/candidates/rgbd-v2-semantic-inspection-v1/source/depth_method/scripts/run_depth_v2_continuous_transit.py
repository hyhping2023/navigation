"""Prepare, execute and audit the explicit continuous-transit navigation candidate."""
import argparse
import json
from pathlib import Path
from run_nav3d_development import ROOT, prepare, native, audit

PROFILE=ROOT/'depth_method/config/femto_depth_v2_continuous_transit_v2.json'
REVISION='rgbd-v2-continuous-transit-dev-v2'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',default='door_cold_start_05,workarea_random_cold_start_06')
    p.add_argument('--duration',type=float,default=120.)
    p.add_argument('--gpus',default='0,1');p.add_argument('--semantic-gpu',type=int,default=6)
    a=p.parse_args();output=a.output.resolve()
    if a.mode=='prepare':
        if json.loads(PROFILE.read_text())['revision']!=REVISION:
            raise ValueError('Entry and explicit configuration revision must agree')
        names=a.cases.split(',')
        if any(not name or Path(name).name!=name for name in names):raise ValueError('Case names only')
        prepare(output,names,a.duration,PROFILE,register_experiment=False)
        file=output/'experiment.json';record=json.loads(file.read_text())
        record.update(entry='depth_method/scripts/run_depth_v2_continuous_transit.py',
            scope='committed_subgoal_transit_native_development',
            baseline='rgbd-v2-surface-contours-dev-v1',live_semantic_inference_required=True,
            free_evidence_rule_changed=False,surface_interpolation_is_measured_endpoint=False,
            height_band_m=0.,full_height_3d_checked=False,hardware_connected=False,
            information_condition='same_fixed_RGBD_two_planes_fixed_start_certificate')
        file.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    else:
        record=json.loads((output/'experiment.json').read_text())
        if record['revision']!=REVISION:raise ValueError('Prepared continuous-transit run required')
        if a.mode=='native':native(output,[int(x) for x in a.gpus.split(',')],a.semantic_gpu)
        else:audit(output)


if __name__=='__main__':main()
