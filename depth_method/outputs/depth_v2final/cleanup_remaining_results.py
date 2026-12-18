"""Resume the same concrete cleanup using disjoint subdirectory tasks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,datetime,hashlib,importlib.util,json,os,shutil,time
F=Path(__file__).resolve().parent;R=F.parents[2];D=R/'depth_method'
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--expected-plan-sha256',required=True);a=parser.parse_args()
    raw=(F/'cleanup_plan.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=a.expected_plan_sha256:raise ValueError('Authorized plan changed')
    if not json.loads((F/'ready_for_cleanup.json').read_text())['passed']:raise ValueError('Final release not ready')
    plan=json.loads(raw);items=plan['targets']+plan['retired_registrations'];targets=[R/r['path'] for r in items]
    for p in targets:
        if p.parent not in [D/'outputs',D/'run',D] or p==F or p==D/'final_selection.json':raise ValueError(str(p))
    spec=importlib.util.spec_from_file_location('original_scoped_cleanup',F/'cleanup_old_results.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    activity=helper.process_scan([str(p) for p in targets]);write(F/'precleanup_activity_resumed.json',activity)
    if activity['local'] or activity['native_host']:raise RuntimeError('Active experiment targets; no resumed deletion')
    atoms=[];parents=[];already_absent=[];began=time.perf_counter()
    def split(p,level=0):
        if p.is_symlink() or not p.is_dir():atoms.append(('files',[p]));return
        if p.is_mount():raise ValueError('Refuse mounted input: '+str(p))
        entries=list(os.scandir(p));directories=[e for e in entries if e.is_dir(follow_symlinks=False)]
        if level>=4 or not directories:atoms.append(('tree',p));return
        files=[Path(e.path) for e in entries if not e.is_dir(follow_symlinks=False)]
        if files:atoms.append(('files',files))
        parents.append(p)
        for entry in directories:split(Path(entry.path),level+1)
    for p in targets:
        if p.exists() or p.is_symlink():split(p)
        else:already_absent.append(str(p.relative_to(R)))
    write(F/'cleanup_resumed_plan.json',dict(top_targets=len(targets),already_absent=already_absent,
        disjoint_subdirectory_tasks=len(atoms),parent_directories=len(parents),workers=32,
        scope_unchanged=True,per_file_size_stat_disabled=True))
    def remove(atom):
        kind,item=atom
        if kind=='tree':shutil.rmtree(item);return dict(kind=kind,path=str(item.relative_to(R)),status='deleted')
        for p in item:p.unlink()
        return dict(kind=kind,parent=str(item[0].parent.relative_to(R)),file_entries=len(item),status='deleted')
    done=0;errors=[]
    with (F/'cleanup_resumed_events.jsonl').open('w') as log:
        with ThreadPoolExecutor(max_workers=32) as pool:
            jobs={pool.submit(remove,atom):atom for atom in atoms}
            for future in as_completed(jobs):
                try:row=future.result();done+=1
                except Exception as exc:row=dict(status='error',error=repr(exc),atom=str(jobs[future])[:500]);errors.append(row)
                log.write(json.dumps(row)+'\n');log.flush()
                if (done+len(errors))%50==0:
                    write(F/'cleanup_progress.json',dict(status='deleting_subdirectories',completed_tasks=done,
                        total_tasks=len(atoms),errors=errors,elapsed_s=time.perf_counter()-began))
            for depth in sorted({len(p.parts) for p in parents},reverse=True):
                level=[p for p in parents if len(p.parts)==depth]
                jobs={pool.submit(p.rmdir):p for p in level}
                for future in as_completed(jobs):
                    try:future.result()
                    except Exception as exc:errors.append(dict(path=str(jobs[future].relative_to(R)),error=repr(exc)))
    leftovers=[str(p.relative_to(R)) for p in targets if p.exists() or p.is_symlink()]
    prior=[json.loads(l) for l in (F/'history/cleanup_attempt_02_cleanup_events.jsonl').read_text().splitlines()]
    known_bytes=sum(r.get('logical_file_bytes',0) for r in prior if r.get('status')=='deleted')
    receipt=dict(status='complete' if not errors and not leftovers else 'incomplete',user_authorized=True,
        deleted_targets=len(targets)-len(leftovers),total_targets=len(targets),
        deleted_output_and_run_entries=len(plan['targets']),retired_registration_files=len(plan['retired_registrations']),
        all_planned_targets_verified_absent=not leftovers,errors=errors,leftovers=leftovers,
        resumed_disjoint_tasks=len(atoms),prior_completed_tasks=len(prior),
        known_prior_completed_logical_file_bytes=known_bytes,
        disk_space_reclaimed_not_measured=True,scope_unchanged=True,
        accounting='Exact top-level target absence checked. Do not infer total file/byte counts: initial helper was stopped mid-directory and resumed without per-file size statistics to avoid NFS RPC overhead.',
        excluded_projects=plan['excluded_projects'],symlinks_followed=False,elapsed_s=time.perf_counter()-began,
        new_native_navigation_runs=0,new_model_calls=0,real_time_accepted=False,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(F/'cleanup_receipt.json',receipt);write(F/'cleanup_progress.json',receipt);print(json.dumps(receipt),flush=True)
    if errors or leftovers:raise RuntimeError('Scoped cleanup has remaining targets; inspect receipt')
if __name__=='__main__':main()
