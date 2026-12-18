"""Explicit live SAM3 / two-plane / native wheel-control development entry."""
import argparse
import json
from pathlib import Path
from run_nav3d_development import prepare, native, audit
from run_depth_v2_two_plane import ROOT

REVISION='rgbd-v2-two-plane-native-dev-v6'
PROFILE=ROOT/'depth_method/config/femto_depth_v2_two_plane_native_v6.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',default='door_cold_start_05,workarea_random_cold_start_06')
    p.add_argument('--duration',type=float,default=120.)
    p.add_argument('--gpus',default='0,1');p.add_argument('--semantic-gpu',type=int,default=6)
    a=p.parse_args();output=a.output.resolve()
    if a.mode=='prepare':
        names=a.cases.split(',')
        if any(not n or Path(n).name!=n for n in names):raise ValueError('Case names only')
        prepare(output,names,a.duration,PROFILE,register_experiment=False)
        file=output/'experiment.json';record=json.loads(file.read_text())
        record.update(entry='depth_method/scripts/run_depth_v2_native.py',
            scope='live_SAM3_two_plane_native_development',task_goal_reporting=True,
            full_height_3d_checked=False,green_cells_are_free=True,
            startup_rotation_assumed_clear=True,hardware_connected=False,
            live_semantic_inference_required=True,archive_semantics_replay=False,
            information_condition='single_fixed_RGBD_two_nominal_planes_original_fixed_start_prior')
        file.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n');return
    record=json.loads((output/'experiment.json').read_text())
    if record['revision']!=REVISION:raise ValueError('Prepared native v6 run required')
    if a.mode=='native':native(output,[int(x) for x in a.gpus.split(',')],a.semantic_gpu)
    else:audit(output)


if __name__=='__main__':main()
