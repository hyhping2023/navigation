"""Original full checks on eight low-load cores from one CPU package."""
from pathlib import Path
import os,json,subprocess,time
H=Path(__file__).resolve().parent;R=H.parents[2];PY=R/'our_method/.venv/bin/python'
allowed=os.sched_getaffinity(0)
def snapshot():
    result={}
    for line in Path('/proc/stat').read_text().splitlines():
        f=line.split()
        if f and f[0].startswith('cpu') and f[0][3:].isdigit():
            n=int(f[0][3:]);v=list(map(int,f[1:]));result[n]=(sum(v[:8]),v[3]+v[4])
    return result
a=snapshot();time.sleep(1);b=snapshot()
load={n:1-(b[n][1]-a[n][1])/max(1,b[n][0]-a[n][0]) for n in allowed}
packages={}
for n in allowed:
    p=int(Path(f'/sys/devices/system/cpu/cpu{n}/topology/physical_package_id').read_text())
    core=int(Path(f'/sys/devices/system/cpu/cpu{n}/topology/core_id').read_text())
    packages.setdefault(p,{}).setdefault(core,[]).append(n)
choices=[]
for package,cores in packages.items():
    best=sorted((min(xs,key=load.get) for xs in cores.values()),key=load.get)[:8]
    if len(best)==8:choices.append((sum(load[n] for n in best),package,best))
_,package,cpu=min(choices);os.sched_setaffinity(0,cpu)
(H/'engineering_execution_environment.json').write_text(json.dumps(dict(cpu_affinity=cpu,
    physical_package=package,sampled_busy_fraction={str(n):load[n] for n in cpu},
    prior_v9_full_failures_preserved=True,prior_v10_partial_failures_preserved=True,original_tests_and_thresholds=True,
    all_checks_required_or_existing_explicit_sync_scope_only=True,
    no_native_retries=True,real_time_acceptance=False),indent=2)+'\n')
with (H/'prepare.log').open('w') as log:
    subprocess.run([str(PY),'depth_method/scripts/run_depth_v2_single_case_stability.py',
        '--revision','v18','--mode','prepare','--output',str(H/'run_01'),'--authorization-receipt',str(H/'authorization_trial_01.json')],cwd=R,
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
        stdout=log,stderr=subprocess.STDOUT,check=True)
print('Original full preparation complete',flush=True)
