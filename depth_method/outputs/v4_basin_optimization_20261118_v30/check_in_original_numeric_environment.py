"""Run the unchanged complete engineering gate with the native CPython executable.

The host venv interpreter is an Anaconda symlink absent inside the container.
Retain its exact installed test packages via PYTHONPATH; record actual commands.
No test/source/filter/threshold substitutions are made.
"""
import json,os,runpy,subprocess,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
HOST_PY=ROOT/'our_method/.venv/bin/python'
SITE=ROOT/'our_method/.venv/lib/python3.12/site-packages'
ORIGINAL_RUN=subprocess.run

def run(command,*args,**kwargs):
    if isinstance(command,list) and command and command[0]==str(HOST_PY):
        assert command[1:3]==['-m','pytest'],command
        command=[sys.executable,*command[1:]]
        env=dict(kwargs['env']);env['PYTHONPATH']+=os.pathsep+str(OUT/'engineering_packages')+os.pathsep+str(SITE);kwargs['env']=env
        (OUT/'engineering_05/actual_engineering_command.json').write_text(json.dumps(dict(
            command=command,python_version=sys.version,python_executable=sys.executable,
            test_packages_site=str(SITE),PYTHONPATH=env['PYTHONPATH'],
            original_sources_tests_thresholds_and_filters_unchanged=True,
            reason='Native container environment isolates host process scheduling and avoids unavailable host Python symlink',
            no_real_time_acceptance_claim=True),indent=2)+'\n')
    return ORIGINAL_RUN(command,*args,**kwargs)

subprocess.run=run
sys.argv=[str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v30/check.py'),
          '--output',str(OUT/'engineering_05')]
runpy.run_path(sys.argv[0],run_name='__main__')
