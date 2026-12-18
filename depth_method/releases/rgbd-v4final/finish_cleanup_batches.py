"""Resume the authorized payload cleanup using disjoint 64-file batches.

Earlier workers are stopped first. Interrupted counters are lower bounds; the
actual cleanup condition is that every listed obsolete payload has disappeared.
Scanning never follows links, and directory removal follows file completion.
"""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import hashlib,html,json,os,shutil,stat,threading,time

FINAL=Path(__file__).resolve().parent;ROOT=FINAL.parents[2]
BASE=ROOT/'classroom_scene/evaluations';LOCK=threading.Lock()
def read(p):return json.loads(p.read_text())
def write(p,d):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def archive(folder):
    dest=FINAL/'history/experiments'/folder.name;dest.mkdir(parents=True,exist_ok=True)
    keep=set();records={}
    for p in folder.iterdir():
        if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.xml') and p.stat().st_size<=2*1024*1024:
            keep.add(p.name)
            if p.suffix=='.json':
                try:records[p.name]=read(p)
                except ValueError:pass
        if p.name=='index.html' and p.is_file() and p.stat().st_size<100000:
            if '历史实验摘要' in p.read_text(errors='replace')[:1000]:keep.add(p.name)
    for name in ['engineering/engineering_gate.json','engineering_v2/engineering_gate.json','audits/audit_summary.json','source/release.json']:
        p=folder/name
        if p.is_file() and p.stat().st_size<=2*1024*1024:
            out=dest/name;out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():shutil.copy2(p,out)
    runs=folder/'runs'
    if runs.is_dir() and not runs.is_symlink():
        for case in runs.iterdir():
            if not case.is_dir() or case.is_symlink():continue
            for name in ['experiment.json','setup_manifest.json','frozen_source_sha256.json',
                f'native/{case.name}/result.json',f'native/{case.name}/scoring_eval_only.json',
                f'native/{case.name}/operable_geometry_eval_only.json',f'native/{case.name}/failure.json','native/scheduler_completion.json']:
                p=case/name
                if p.is_file() and p.stat().st_size<=2*1024*1024:
                    out=dest/'runs'/case.name/name;out.parent.mkdir(parents=True,exist_ok=True)
                    if not out.exists():shutil.copy2(p,out)
    if not (dest/'top_level_records.json').exists():write(dest/'top_level_records.json',records)
    if not (dest/'retained_metadata.json').exists():
        write(dest/'retained_metadata.json',dict(original_directory=str(folder.relative_to(ROOT)),
            preserved_top_level_files=sorted(keep),sha256={n:sha(folder/n) for n in keep},
            raw_navigation_reproducible_after_cleanup=False,user_authorized_payload_removal=True))
    return keep

def main():
    plan=read(FINAL/'cleanup_plan.json');handover=read(FINAL/'cleanup_batch_handover.json')
    assert not (FINAL/'cleanup_receipt.json').exists(),'Inspect existing final receipt first'
    folders={i['name']:BASE/i['name'] for i in plan['eligible']}
    assert all(p.parent==BASE and p.name.startswith('kitchen20_') and not p.is_symlink() for p in folders.values())
    for pid in handover['stopped_owned_workers']:
        try:
            args=Path(f'/proc/{pid}/cmdline').read_bytes()
            assert b'cleanup_experiments.py' not in args and b'finish_cleanup_parallel.py' not in args
        except FileNotFoundError:pass
    keeps={};state={};warnings=[];directories={};file_jobs=[];last=0.
    for name,p in folders.items():
        keeps[name]=archive(p)
        old=handover['per_experiment'].get(name,{})
        state[name]=dict(experiment=name,deleted_files=old.get('deleted_files',0),
            deleted_directories=old.get('deleted_directories',0),deleted_logical_bytes=old.get('deleted_logical_bytes',0),finished=False,errors=[])
    def progress(force=False):
        nonlocal last
        if not force and time.monotonic()-last<2:return
        last=time.monotonic()
        with LOCK:
            entries=[dict(d) for d in state.values()]
        write(FINAL/'cleanup_progress.json',dict(status='deleting_file_batches',experiments=len(entries),
            deleted_files=sum(d['deleted_files'] for d in entries),deleted_directories=sum(d['deleted_directories'] for d in entries),
            deleted_logical_bytes=sum(d['deleted_logical_bytes'] for d in entries),
            counters_are_lower_bounds=True,entries=entries))
    def scan(name,folder):
        files=[];children=[]
        with os.scandir(folder) as entries:
            for entry in entries:
                if folder==folders[name] and entry.name in keeps[name]:continue
                path=folder/entry.name
                if entry.is_dir(follow_symlinks=False):children.append(path)
                else:
                    info=entry.stat(follow_symlinks=False)
                    files.append((path,0 if stat.S_ISLNK(info.st_mode) else info.st_size))
        return name,files,children
    def delete_files(name,files):
        count=size=0;errors=[]
        for path,length in files:
            try:os.unlink(path);count+=1;size+=length
            except FileNotFoundError:pass
            except OSError as error:errors.append(dict(path=str(path.relative_to(ROOT)),error=repr(error)))
        with LOCK:
            state[name]['deleted_files']+=count;state[name]['deleted_logical_bytes']+=size;warnings.extend(errors)
    def remove_dir(name,path):
        try:
            path.rmdir()
            with LOCK:state[name]['deleted_directories']+=1
        except FileNotFoundError:pass
        except OSError as error:
            with LOCK:warnings.append(dict(path=str(path.relative_to(ROOT)),error=repr(error)))
    progress(True)
    with ThreadPoolExecutor(max_workers=32) as scans,ThreadPoolExecutor(max_workers=128) as deletes:
        pending={scans.submit(scan,n,p) for n,p in folders.items()}
        while pending:
            completed,pending=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for future in completed:
                name,files,children=future.result()
                for child in children:
                    directories[child]=name;pending.add(scans.submit(scan,name,child))
                for start in range(0,len(files),64):file_jobs.append(deletes.submit(delete_files,name,files[start:start+64]))
            progress()
        pending=set(file_jobs)
        while pending:
            completed,pending=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for future in completed:future.result()
            progress()
        for depth in sorted({len(p.parts) for p in directories},reverse=True):
            jobs=[deletes.submit(remove_dir,n,p) for p,n in directories.items() if len(p.parts)==depth]
            for job in jobs:job.result()
            progress()
    for name,folder in folders.items():
        remaining=[str(p.relative_to(ROOT)) for p in folder.iterdir() if p.name not in keeps[name]]
        state[name]['errors']=remaining;state[name]['finished']=not remaining
        if not remaining:
            (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>历史实验摘要</title><h1>'+html.escape(name)+'</h1><p>按用户2026-11-13要求，旧视频、逐帧RGB-D、点云、地图及重复快照已清理。原成绩和失败摘要保留，不能重放原始导航。</p><p><a href="../../../depth_method/releases/rgbd-v4final/index.html">当前最终版</a></p>')
        write(folder/'cleanup_receipt.json',dict(state[name],metadata_archive=str((FINAL/'history/experiments'/name).relative_to(ROOT)),
            counters_are_lower_bounds=True,canonical_source_code_removed=False))
    results=list(state.values());passed=all(d['finished'] for d in results)
    receipt=dict(passed=passed,status='complete' if passed else 'incomplete',cleaned_experiments=len(results),
        deleted_files=sum(d['deleted_files'] for d in results),deleted_directories=sum(d['deleted_directories'] for d in results),
        deleted_logical_bytes=sum(d['deleted_logical_bytes'] for d in results),counters_are_lower_bounds=True,
        results=results,preserved_full=plan['preserved_full'],historical_scores_rewritten=False,
        canonical_source_code_removed=False,duplicate_runtime_snapshots_removed=True,map_or_models_removed=False,
        radar_memory_wam_modified=False,scan_workers=32,delete_workers=128,operation_warnings=warnings,
        cleanup_condition='all_enumerated_obsolete_payloads_absent')
    write(FINAL/'cleanup_receipt.json',receipt);write(FINAL/'cleanup_progress.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('results','preserved_full','operation_warnings')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
