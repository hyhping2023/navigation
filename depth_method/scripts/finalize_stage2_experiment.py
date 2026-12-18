"""Wait for this registered batch, then replay, render and validate it."""
from pathlib import Path
import concurrent.futures,json,os,subprocess,time

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_stage2_20261030_preflight_v1'
ROUND=ROOT/'depth_method/outputs/femto_stage2_native_20261030_v1'
REPORT=ROOT/'depth_method/outputs/femto_stage2_review_20261030_v1'
PYTHON=ROOT/'our_method/.venv/bin/python'


def main():
    REPORT.mkdir(parents=True,exist_ok=False);(REPORT/'cases').mkdir();(PRE/'leases').mkdir()
    cases=json.loads((PRE/'experiment.json').read_text())['cases']
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def one(name):
        folder=ROUND/name;began=time.monotonic()
        while not (folder/'result.json').exists():
            if (folder/'failure.json').exists():raise RuntimeError(str(folder/'failure.json'))
            if time.monotonic()-began>7200:raise TimeoutError(name)
            time.sleep(2.)
        commands=[['replay_stage2_leases.py','--case',str(folder),'--output',str(PRE/'leases'/f'{name}.json')],
                  ['render_stage2_case.py','--case',str(folder),'--output',str(REPORT/'cases'/name)]]
        for command in commands:
            with (REPORT/(name+'_'+command[0]+'.log')).open('w')as log:
                subprocess.run([str(PYTHON),str(ROOT/'depth_method/scripts'/command[0]),*command[1:]],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(json.dumps({'case':name,'replayed_and_rendered':True}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:
        list(pool.map(one,cases))
    result=subprocess.run([str(PYTHON),str(ROOT/'depth_method/scripts/validate_stage2_experiment.py'),
        '--round',str(ROUND),'--output',str(PRE/'validation_final.json')],env=env,capture_output=True,text=True)
    (REPORT/'validation.log').write_text(result.stdout+result.stderr)
    subprocess.run([str(PYTHON),str(ROOT/'depth_method/scripts/build_stage2_report.py'),
        '--round',str(ROUND),'--output',str(REPORT)],env=env,check=True)
    (PRE/'completion_receipt.json').write_text(json.dumps({'native_cases':len(cases),
        'validation_passed':result.returncode==0,'report':str(REPORT/'Femto_Stage2_Review.html'),
        'old_results_rewritten':False,'navigation_acceptance':False},indent=2)+'\n')


if __name__=='__main__':main()
