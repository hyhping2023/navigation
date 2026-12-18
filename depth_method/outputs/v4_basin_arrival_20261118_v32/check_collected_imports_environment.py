"""Run the full original suite with imported-heap freezing recorded separately."""
import hashlib,json,os,runpy,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
HOOK=OUT/'engineering_environment';ORIGINAL_RUN=subprocess.run
os.environ['NAV_ENGINEERING_GC_RECEIPT']=str(OUT/'engineering_02/imported_heap_environment.json')

def run(command,*args,**kwargs):
    if isinstance(command,list) and command[1:3]==['-m','pytest']:
        command=[*command,'-p','engineering_gc_setup']
        env=dict(kwargs['env']);env['PYTHONPATH']=str(HOOK)+os.pathsep+env['PYTHONPATH'];kwargs['env']=env
        (OUT/'engineering_02/actual_engineering_command.json').write_text(json.dumps(dict(
            command=command,PYTHONPATH=env['PYTHONPATH'],
            plugin_sha256=hashlib.sha256((HOOK/'engineering_gc_setup.py').read_bytes()).hexdigest(),
            purpose='Measure imported-heap GC interference without disabling automatic GC for new objects',
            no_native_navigation_environment_changed=True,no_real_time_acceptance_claim=True,
            all_original_tests_and_real_time_assertions_run=True),indent=2)+'\n')
    return ORIGINAL_RUN(command,*args,**kwargs)

subprocess.run=run
sys.argv=[str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v32/check.py'),
          '--output',str(OUT/'engineering_02')]
runpy.run_path(sys.argv[0],run_name='__main__')
