"""Finish the additional v2 case, retaining the original four-case report."""
from pathlib import Path
import json,os,shutil,subprocess,time

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_stage2_20261030_preflight_v2'
ROUND=ROOT/'depth_method/outputs/femto_stage2_native_20261030_v2'
REPORT=ROOT/'depth_method/outputs/femto_stage2_review_20261030_v1'
NAME='workarea_random_cold_start_06'


def main():
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');python=ROOT/'our_method/.venv/bin/python'
    began=time.monotonic();folder=ROUND/NAME
    while not (folder/'result.json').exists():
        if (folder/'failure.json').exists():raise RuntimeError('v2 native failure preserved')
        if time.monotonic()-began>7200:raise TimeoutError('v2 completion wait')
        time.sleep(2.)
    (PRE/'leases').mkdir();(REPORT/'v2_cases').mkdir()
    for script,arguments in [
        ('replay_stage2_leases.py',['--case',str(folder),'--output',str(PRE/'leases'/f'{NAME}.json')]),
        ('render_stage2_case.py',['--case',str(folder),'--output',str(REPORT/'v2_cases'/NAME)]),
        ('validate_stage2_incremental.py',['--round',str(ROUND),'--output',str(PRE/'validation_final.json')])]:
        with (REPORT/('v2_'+script+'.log')).open('w')as log:
            subprocess.run([str(python),str(ROOT/'depth_method/scripts'/script),*arguments],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    while not (ROOT/'depth_method/outputs/femto_stage2_20261030_preflight_v1/completion_receipt.json').exists():
        if time.monotonic()-began>7200:raise TimeoutError('v1 finalization wait')
        time.sleep(2.)
    old=REPORT/'Femto_Stage2_Review.html'
    shutil.copy2(old,REPORT/'V1_Four_Case_Review.html')
    subprocess.run([str(python),str(ROOT/'depth_method/scripts/build_stage2_report.py'),
        '--round',str(ROOT/'depth_method/outputs/femto_stage2_native_20261030_v1'),'--output',str(REPORT)],env=env,check=True)
    (PRE/'completion_receipt.json').write_text(json.dumps({'native_cases':1,'original_initial_state':NAME,
        'parent_cases_not_merged_into_denominator':True,'validation_passed':True,
        'report':str(old),'old_native_scores_rewritten':False},indent=2)+'\n')


if __name__=='__main__':main()
