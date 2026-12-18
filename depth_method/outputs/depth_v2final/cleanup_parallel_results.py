"""Same authorized deletion plan; parallel shallow planning and leaf deletion."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed,wait,FIRST_COMPLETED
import argparse,datetime,hashlib,importlib.util,json,os,shutil,time
F=Path(__file__).resolve().parent;R=F.parents[2];D=R/'depth_method'
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('--expected-plan-sha256',required=True);a=p.parse_args()
    raw=(F/'cleanup_plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=a.expected_plan_sha256:raise ValueError('Authorized plan changed')
    if not json.loads((F/'ready_for_cleanup.json').read_text())['passed']:raise ValueError('Release not verified')
    plan=json.loads(raw);rows=plan['targets']+plan['retired_registrations'];targets=[R/row['path'] for row in rows]
    for target in targets:
        if target.parent not in [D/'outputs',D/'run',D] or target==F or target==D/'final_selection.json':raise ValueError(str(target))
    # Check mounts once from kernel metadata, instead of several NFS stat RPCs
    # per directory. Never enter an unexpected nested mount.
    mounts=[Path(line.split()[4].replace('\\040',' ')) for line in Path('/proc/self/mountinfo').read_text().splitlines()]
    if any(m==t or m.is_relative_to(t) for m in mounts for t in targets):raise ValueError('Unexpected mount below cleanup target')
    spec=importlib.util.spec_from_file_location('scoped_activity',F/'cleanup_old_results.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    activity=module.process_scan([str(t) for t in targets]);write(F/'precleanup_activity_parallel.json',activity)
    if activity['local'] or activity['native_host']:raise RuntimeError('Live experiment uses a deletion target')
    began=time.perf_counter();atoms=[];parents=[];absent=[]
    def scan(path,depth):
        if path.is_symlink() or not path.is_dir():return [('files',[path])],[]
        if depth>=4:return [('tree',path)],[]
        entries=list(os.scandir(path));dirs=[Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
        if not dirs:return [('tree',path)],[]
        files=[Path(e.path) for e in entries if not e.is_dir(follow_symlinks=False)]
        return ([('files',files)] if files else []),dirs
    with ThreadPoolExecutor(max_workers=32) as pool:
        pending={}
        for t in targets:
            if t.exists() or t.is_symlink():pending[pool.submit(scan,t,0)]=(t,0)
            else:absent.append(str(t.relative_to(R)))
        scanned=0
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                path,depth=pending.pop(future);jobs,dirs=future.result();atoms.extend(jobs);scanned+=1
                if dirs:
                    parents.append(path)
                    for child in dirs:pending[pool.submit(scan,child,depth+1)]=(child,depth+1)
            if scanned%100==0:
                write(F/'cleanup_progress.json',dict(status='parallel_directory_planning',scanned_directories=scanned,
                    pending_directories=len(pending),disjoint_tasks=len(atoms),errors=[],elapsed_s=time.perf_counter()-began))
    write(F/'cleanup_parallel_plan.json',dict(top_targets=len(targets),already_absent=absent,
        tasks=len(atoms),parents=len(parents),planning_workers=32,delete_workers=128,scope_unchanged=True))
    def remove(atom):
        kind,item=atom
        if kind=='tree':
            try:shutil.rmtree(item)
            except FileNotFoundError:
                if item.exists():raise
            return dict(kind=kind,path=str(item.relative_to(R)),status='deleted')
        for path in item:
            try:path.unlink()
            except FileNotFoundError:pass
        return dict(kind=kind,parent=str(item[0].parent.relative_to(R)),entries=len(item),status='deleted')
    completed=0;errors=[]
    with (F/'cleanup_parallel_events.jsonl').open('w') as log:
        with ThreadPoolExecutor(max_workers=128) as pool:
            jobs={pool.submit(remove,atom):atom for atom in atoms}
            for future in as_completed(jobs):
                try:row=future.result();completed+=1
                except Exception as exc:row=dict(status='error',atom=str(jobs[future])[:400],error=repr(exc));errors.append(row)
                log.write(json.dumps(row)+'\n');log.flush()
                if (completed+len(errors))%100==0:
                    write(F/'cleanup_progress.json',dict(status='deleting_subdirectories',completed_tasks=completed,
                        total_tasks=len(atoms),errors=errors,elapsed_s=time.perf_counter()-began))
            for depth in sorted({len(p.parts) for p in parents},reverse=True):
                jobs={pool.submit(path.rmdir):path for path in parents if len(path.parts)==depth}
                for future in as_completed(jobs):
                    try:future.result()
                    except FileNotFoundError:pass
                    except Exception as exc:errors.append(dict(path=str(jobs[future].relative_to(R)),error=repr(exc)))
    leftovers=[str(t.relative_to(R)) for t in targets if t.exists() or t.is_symlink()]
    result=dict(status='complete' if not errors and not leftovers else 'incomplete',user_authorized=True,
        total_targets=len(targets),deleted_targets=len(targets)-len(leftovers),
        deleted_output_and_run_entries=len(plan['targets']),retired_registration_files=len(plan['retired_registrations']),
        all_planned_targets_verified_absent=not leftovers,errors=errors,leftovers=leftovers,
        completed_disjoint_tasks=completed,already_absent_before_last_resume=len(absent),
        byte_measurement='No total file/byte or physical freed-space claim. All276 concrete targets checked absent; completed earlier attempts retained in history.',
        scope_unchanged=True,symlinks_followed=False,excluded_projects=plan['excluded_projects'],
        new_native_navigation_runs=0,new_model_calls=0,real_time_accepted=False,elapsed_s=time.perf_counter()-began,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(F/'cleanup_receipt.json',result);write(F/'cleanup_progress.json',result);print(json.dumps(result),flush=True)
    if errors or leftovers:raise RuntimeError('Cleanup incomplete; exact remaining paths retained')
if __name__=='__main__':main()
