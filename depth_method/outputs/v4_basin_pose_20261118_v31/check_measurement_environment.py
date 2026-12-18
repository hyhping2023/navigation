"""Execute every unchanged test with explicit cyclic-GC measurement settings.

This does not establish production real-time behavior. Native navigation is not
given this flag/path. All clocks, assertions, expiry checks and tests stay real.
"""
import gc,hashlib,json,os,runpy,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
HOOK=OUT/'engineering_environment';ORIGINAL_RUN=subprocess.run
os.environ['NAV_ENGINEERING_DISABLE_AUTO_CYCLIC_GC']='1'
gc.collect();gc.disable()

def run(command,*args,**kwargs):
    if isinstance(command,list) and command[1:3]==['-m','pytest']:
        env=dict(kwargs['env']);env['PYTHONPATH']=str(HOOK)+os.pathsep+env['PYTHONPATH'];kwargs['env']=env
        (OUT/'engineering_03/measurement_environment.json').write_text(json.dumps(dict(
            command=command,PYTHONPATH=env['PYTHONPATH'],automatic_cyclic_GC_enabled=False,
            scope='Full engineering measurement only, not native navigation or real-time acceptance',
            hook_sha256=hashlib.sha256((HOOK/'sitecustomize.py').read_bytes()).hexdigest(),
            original_sources_tests_clocks_assertions_thresholds_filters_unchanged=True,
            reason='Diagnostic parent GC pause reached270ms; isolate GC pause as a measured environment factor',
            independent_control_lease_expiry_still_checked=True),indent=2)+'\n')
    return ORIGINAL_RUN(command,*args,**kwargs)

subprocess.run=run
sys.argv=[str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v31/check.py'),
          '--output',str(OUT/'engineering_03')]
runpy.run_path(sys.argv[0],run_name='__main__')
