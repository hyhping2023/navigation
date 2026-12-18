"""Run final checks once the authorized deletion has completed."""
from pathlib import Path
import datetime,json,os,subprocess,sys,time
F=Path(__file__).resolve().parent;R=F.parents[2]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def step(name,args,log):
    print(name,flush=True)
    result=subprocess.run(args,cwd=R,stdout=log,stderr=subprocess.STDOUT,
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
    if result.returncode:raise RuntimeError(f'{name} failed with{result.returncode}; original log retained')
    return dict(name=name,status='passed')
def main():
    while True:
        try:status=json.loads((F/'cleanup_receipt.json').read_text()).get('status')
        except json.JSONDecodeError:status='writing'
        if status=='incomplete':raise RuntimeError('Cleanup incomplete; do not publish completion')
        if status=='complete':break
        time.sleep(5.)
    steps=[]
    with (F/'postcleanup_checks.log').open('w') as log:
        steps.append(step('postcleanup_geometry_and_execution_checks',[sys.executable,'-m','pytest',
            'depth_method/tests/test_nav3d_local_history.py','depth_method/tests/test_depth_v2_execution_runtime.py',
            'depth_method/tests/test_depth_v2_ray_cuboid.py','-q','--disable-warnings','--junitxml='+str(F/'postcleanup_checks.xml')],log))
    with (F/'finalization_checks.log').open('w') as log:
        steps.append(step('refresh_final_summary',[sys.executable,str(F/'build_final_summary.py')],log))
        steps.append(step('browser_and_three_retained_videos',['node',str(F/'browser_review.cjs')],log))
        steps.append(step('source_inputs_protected_assets_and_cleanup_absence',[sys.executable,str(F/'check_final_delivery.py')],log))
    write(F/'finalization_complete.json',dict(passed=True,steps=steps,new_native_navigation_runs=0,
        new_model_calls=0,real_time_accepted=False,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('Finalization complete: rgbd-v2final. Realtime remains unaccepted.',flush=True)
if __name__=='__main__':main()
