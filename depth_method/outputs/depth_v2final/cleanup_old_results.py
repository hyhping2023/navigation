"""Apply only the concrete, user-authorized depth result cleanup plan."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,datetime,hashlib,json,os,stat,subprocess,time
F=Path(__file__).resolve().parent;R=F.parents[2];D=R/'depth_method'
def write(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def process_scan(targets):
    # Inspect only path-bearing command arguments and the one experiment-output
    # variable; never print complete process environments.
    code='''import os,json,pathlib
targets=json.loads(TARGETS)
found=[];ignored=[]
def matched(value):return any(value==p or value.startswith(p+'/') for p in targets)
for e in os.scandir('/proc'):
 if not e.name.isdecimal():continue
 try:
  args=(pathlib.Path(e.path)/'cmdline').read_bytes().decode(errors='replace').split('\\0')
  env=(pathlib.Path(e.path)/'environ').read_bytes().decode(errors='replace').split('\\0')
  path=next((v.split('=',1)[1] for v in env if v.startswith('FEMTO_STARTUP_OUTPUT=')), '')
  if matched(path) or any(matched(a) for a in args):
   # An orphan NVIDIA telemetry transmitter inherits the old output marker
   # but is not a navigation writer. Exclude only this exact executable,
   # after proving its cwd, arguments and every file descriptor avoid targets.
   fd_paths=[]
   for fd in os.scandir(e.path+'/fd'):
    try:fd_paths.append(os.readlink(fd.path))
    except FileNotFoundError:pass
   cwd=os.readlink(e.path+'/cwd')
   telemetry=bool(args and pathlib.Path(args[0]).name=='omni.telemetry.transmitter')
   if telemetry and not matched(cwd) and not any(matched(a) for a in args+fd_paths):
    ignored.append(dict(pid=int(e.name),reason='Inherited output marker only; exact telemetry executable, no target arguments/cwd/openFD'))
   else:found.append(dict(pid=int(e.name),experiment_output=path))
 except OSError:pass
print(json.dumps(dict(blocking=found,ignored_telemetry=ignored)))
'''.replace('TARGETS',repr(json.dumps(targets)))
    local=subprocess.run([os.sys.executable,'-c',code],capture_output=True,text=True,check=True)
    remote=subprocess.run(['ssh','-o','BatchMode=yes','fyp','python3','-'],input=code,capture_output=True,text=True,check=True)
    a=json.loads(local.stdout);b=json.loads(remote.stdout)
    return dict(local=a['blocking'],native_host=b['blocking'],ignored_telemetry=a['ignored_telemetry']+b['ignored_telemetry'])

def remove(path):
    start=time.perf_counter();counts=dict(files=0,directories=0,symlinks=0,logical_file_bytes=0)
    def unlink(name,fd):
        s=os.stat(name,dir_fd=fd,follow_symlinks=False)
        os.unlink(name,dir_fd=fd)
        if stat.S_ISLNK(s.st_mode):counts['symlinks']+=1
        else:counts['files']+=1;counts['logical_file_bytes']+=s.st_size
    if path.is_symlink():path.unlink();counts['symlinks']+=1
    elif path.is_dir():
        if os.path.ismount(path):raise ValueError('Do not remove mounted data: '+str(path))
        def error(exc):raise exc
        for parent,dirs,files,fd in os.fwalk(path,topdown=False,onerror=error,follow_symlinks=False):
            for name in files:unlink(name,fd)
            for name in dirs:
                s=os.stat(name,dir_fd=fd,follow_symlinks=False)
                if stat.S_ISLNK(s.st_mode):unlink(name,fd)
                else:os.rmdir(name,dir_fd=fd);counts['directories']+=1
        path.rmdir();counts['directories']+=1
    else:
        s=path.stat();path.unlink();counts['files']+=1;counts['logical_file_bytes']+=s.st_size
    return dict(path=str(path.relative_to(R)),**counts,seconds=time.perf_counter()-start,status='deleted')

def main():
    p=argparse.ArgumentParser();p.add_argument('--expected-plan-sha256',required=True);a=p.parse_args()
    raw=(F/'cleanup_plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=a.expected_plan_sha256:raise ValueError('Concrete cleanup plan changed')
    ready=json.loads((F/'ready_for_cleanup.json').read_text())
    if not ready.get('passed'):raise ValueError('Verify final source, inputs, entry and report before deletion')
    plan=json.loads(raw);items=plan['targets']+plan['retired_registrations'];targets=[]
    for item in items:
        path=R/item['path']
        if path.parent not in [D/'outputs',D/'run',D] or path==F or path==D/'final_selection.json':
            raise ValueError('Cleanup target outside explicit scope: '+str(path))
        if not path.exists() and not path.is_symlink():raise ValueError('Target unexpectedly absent before cleanup: '+str(path))
        targets.append(path)
    activity=process_scan([str(p) for p in targets]);write(F/'precleanup_activity.json',activity)
    if activity['local'] or activity['native_host']:raise RuntimeError('An experiment is still using a deletion target; do not delete live results')
    results=[];errors=[];began=time.perf_counter()
    with (F/'cleanup_events.jsonl').open('w') as stream:
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs={pool.submit(remove,path):path for path in targets}
            for future in as_completed(jobs):
                path=jobs[future]
                try:row=future.result();results.append(row)
                except Exception as exc:
                    row=dict(path=str(path.relative_to(R)),status='error',error=repr(exc));errors.append(row)
                stream.write(json.dumps(row)+'\n');stream.flush()
                if (len(results)+len(errors))%10==0:
                    write(F/'cleanup_progress.json',dict(completed=len(results),errors=errors,total=len(items),
                        logical_file_bytes=sum(r['logical_file_bytes'] for r in results),elapsed_s=time.perf_counter()-began))
    leftover=[str(path.relative_to(R)) for path in targets if path.exists() or path.is_symlink()]
    receipt=dict(status='complete' if not errors and not leftover else 'incomplete',user_authorized=True,
        deleted_targets=len(results),total_targets=len(items),deleted_output_and_run_entries=len(plan['targets']),
        retired_registration_files=len(plan['retired_registrations']),
        files=sum(r['files'] for r in results),directories=sum(r['directories'] for r in results),
        symlinks=sum(r['symlinks'] for r in results),logical_file_bytes=sum(r['logical_file_bytes'] for r in results),
        byte_measurement='Sum of deleted file sizes, not a measurement of physical disk space reclaimed or unique hardlink blocks',
        kept=[str(F.relative_to(R)),'depth_method/releases/rgbd-v2final','our_method','memory-bench','wam_nav','classroom_scene'],
        symlinks_followed=False,errors=errors,leftover=leftover,elapsed_s=time.perf_counter()-began,
        native_navigation_runs=0,new_model_calls=0,real_time_accepted=False,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(F/'cleanup_receipt.json',receipt);write(F/'cleanup_progress.json',receipt)
    print(json.dumps(receipt),flush=True)
    if errors or leftover:raise RuntimeError('Cleanup incomplete; exact errors retained')

if __name__=='__main__':main()
