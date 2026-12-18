"""Explicit independent fixed-start experiment; published/default entries stay intact."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from run_nav3d_development import ROOT,PYTHON,prepare,native,read,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['prepare','native','audit'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execution-mode',choices=['functional','realtime'])
    parser.add_argument('--measurement-model',choices=['original','ideal-rtx'])
    parser.add_argument('--duration',type=float,default=180.)
    parser.add_argument('--gpus',default='0,5');parser.add_argument('--semantic-gpu',type=int,default=7)
    args=parser.parse_args();output=args.output.resolve()
    if args.mode=='prepare':
        if args.execution_mode is None:parser.error('--execution-mode is required: functional pauses physics; realtime keeps source-clock expiry')
        if args.measurement_model is None:parser.error('--measurement-model is required: original keeps the 15 mm model; ideal-rtx is an independent simulation condition')
        functional=args.execution_mode=='functional'
        ideal=args.measurement_model=='ideal-rtx'
        filename=(('femto_depth_v2_calibrated_proxy_sync_v3.json' if functional else 'femto_depth_v2_calibrated_proxy_v3.json') if ideal else
                  ('femto_depth_v2_verified_start_original_sync_v3.json' if functional else 'femto_depth_v2_verified_start_original_v3.json'))
        config_path=ROOT/'depth_method/config'/filename
        prepare(output,['door_cold_start_05','workarea_random_cold_start_06'],args.duration,config_path,register_experiment=False)
        record=read(output/'experiment.json');settings=read(config_path)['depth_v2']
        record.update(scope=('independent_verified_20mm_start_and_ideal_RTX_measurement_development' if ideal else
                             'independent_verified_20mm_start_original_measurement_error_development'),
            entry='depth_method/scripts/run_depth_v2_verified_start.py',execution_mode=args.execution_mode,
            measurement_model=args.measurement_model,
            information_condition=('fixed_verified_0p50m_start_20mm_to_1150mm_with_support_and_ideal_RTX_calibration' if ideal else
                                   'fixed_verified_0p50m_start_20mm_to_1150mm_with_support_and_original_depth_error_model'),
            additional_setup_information=True,physics_paused_for_inference=functional,real_capture_clock=not functional,
            hardware_realtime_accepted=False,physical_sensor_calibration_accepted=False,
            original_measurement_error_model_preserved=not ideal,original_conditions_navigation_comparison=False,
            verified_start_contract=settings['verified_start'],simulation_measurement_contract=settings.get('simulation_measurement_contract'),
            synchronous_direct_cover_budget_s=settings['direct_cover_budget_s'] if functional else None,
            default_selection_changed=False)
        write(output/'experiment.json',record)
    elif args.mode=='native':native(output,[int(g) for g in args.gpus.split(',')],args.semantic_gpu)
    else:
        script=output/'frozen_source/depth_method/scripts/audit_depth_v2_verified_start.py'
        if not script.exists():raise ValueError('This entry requires its own frozen audit script')
        for case in read(output/'experiment.json')['cases']:
            folder=output/'native'/case
            if not (folder/'result.json').exists():raise ValueError('No completed result for '+case)
            subprocess.run([str(PYTHON),str(script),'--case',str(folder),'--output',str(output/(case+'_brake_audit.json'))],
                check=True,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))


if __name__=='__main__':main()
