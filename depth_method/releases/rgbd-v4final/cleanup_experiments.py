"""User-authorized cleanup of retired classroom depth experiment payloads.

Only enumerated kitchen20 evaluation directories are eligible. Keep compact
scores/failures and provenance; never follow a symlink while deleting data.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import html
import json
import os
import stat
import threading
import time

FINAL=Path(__file__).resolve().parent
ROOT=FINAL.parents[2]
BASE=ROOT/'classroom_scene/evaluations'
LOCK=threading.Lock()
STATE={}

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    temp=p.with_name(p.name+'.tmp')
    temp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');temp.replace(p)

def save_progress():
    with LOCK:
        entries=list(STATE.values())
        write(FINAL/'cleanup_progress.json',dict(status='running',experiments=len(entries),
            finished=sum(d.get('finished',False) for d in entries),
            deleted_files=sum(d['deleted_files'] for d in entries),
            deleted_directories=sum(d['deleted_directories'] for d in entries),
            deleted_logical_bytes=sum(d['deleted_logical_bytes'] for d in entries),entries=entries))

def remove(path,counts):
    info=path.lstat()
    if stat.S_ISDIR(info.st_mode):
        with os.scandir(path) as scan:
            for entry in scan:remove(path/entry.name,counts)
        path.rmdir();counts['deleted_directories']+=1
    else:
        path.unlink();counts['deleted_files']+=1
        if not stat.S_ISLNK(info.st_mode):counts['deleted_logical_bytes']+=info.st_size
    if (counts['deleted_files']+counts['deleted_directories'])%1000==0:save_progress()

def clean(item):
    folder=BASE/item['name']
    assert folder.parent==BASE and folder.name.startswith('kitchen20_') and not folder.is_symlink()
    archive=FINAL/'history/experiments'/folder.name;archive.mkdir(parents=True,exist_ok=False)
    counts=dict(experiment=folder.name,deleted_files=0,deleted_directories=0,
        deleted_logical_bytes=0,finished=False,errors=[])
    with LOCK:STATE[folder.name]=counts
    summary={}
    # Preserve small top-level records verbatim, including original failures.
    retained=[]
    for entry in folder.iterdir():
        if entry.is_file() and not entry.is_symlink() and entry.suffix in ('.json','.xml') and entry.stat().st_size<=2*1024*1024:
            retained.append(entry.name)
            if entry.suffix=='.json':
                try:summary[entry.name]=read(entry)
                except (ValueError,OSError):pass
    for n in ['engineering/engineering_gate.json','engineering_v2/engineering_gate.json',
              'audits/audit_summary.json','source/release.json']:
        p=folder/n
        if p.is_file() and not p.is_symlink() and p.stat().st_size<=2*1024*1024:
            dest=archive/n;dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(p.read_bytes())
    # Individual final results and source/input bindings survive raw-frame removal.
    runs=folder/'runs'
    if runs.is_dir() and not runs.is_symlink():
        for case in runs.iterdir():
            if not case.is_dir() or case.is_symlink():continue
            for relative in ['experiment.json','setup_manifest.json','frozen_source_sha256.json',
                f'native/{case.name}/result.json',f'native/{case.name}/scoring_eval_only.json',
                f'native/{case.name}/operable_geometry_eval_only.json',
                f'native/{case.name}/failure.json','native/scheduler_completion.json']:
                source=case/relative
                if source.is_file() and not source.is_symlink() and source.stat().st_size<=2*1024*1024:
                    dest=archive/'runs'/case.name/relative;dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(source.read_bytes())
    write(archive/'top_level_records.json',summary)
    write(archive/'retained_metadata.json',dict(original_directory=str(folder.relative_to(ROOT)),
        preserved_top_level_files=retained,sha256={n:sha(folder/n) for n in retained},
        raw_navigation_reproducible_after_cleanup=False,user_authorized_payload_removal=True))
    for entry in list(folder.iterdir()):
        if entry.name in retained:continue
        try:remove(entry,counts)
        except OSError as error:counts['errors'].append(dict(path=str(entry.relative_to(ROOT)),error=repr(error)))
    details=html.escape(json.dumps({k:summary[k] for k in ['navigation_summary.json','v4_task_scores.json','execution_status.json'] if k in summary},ensure_ascii=False,indent=2))
    (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>历史实验摘要</title><h1>'+html.escape(folder.name)+'</h1><p>按用户2026-11-13要求，旧视频、逐帧点云、地图和重复快照已清理。原成绩及失败结论未重计；本目录只保留摘要，不能重放原始导航。</p><p><a href="../../../depth_method/releases/rgbd-v4final/index.html">当前最终版</a></p><pre>'+details+'</pre>')
    counts['finished']=not counts['errors'];write(folder/'cleanup_receipt.json',dict(counts,
        metadata_archive=str(archive.relative_to(ROOT)),source_code_removed=False,models_removed=False))
    save_progress();print(json.dumps({k:v for k,v in counts.items() if k!='errors'}),flush=True)
    return counts

def main():
    assert not (FINAL/'cleanup_plan.json').exists(),'Cleanup has already been planned; inspect receipt before resuming'
    keep={'kitchen20_v1','kitchen20_blackboard_start_20261109_v1',
        'kitchen20_v4_operable_20261113_v16','kitchen20_v4_operable_20261113_v16_repeat_01',
        'kitchen20_v4_operable_20261113_v16_repeat_02','kitchen20_v4_operable_20261113_v16_stability',
        'kitchen20_v4_operable_20261113_v17'}
    registration=read(ROOT/'classroom_scene/current_evaluation.json')
    for name in registration['map_and_suite_sha256']:
        path=ROOT/name
        if path.is_relative_to(BASE):keep.add(path.relative_to(BASE).parts[0])
    items=[dict(name=p.name) for p in sorted(BASE.iterdir()) if p.is_dir() and not p.is_symlink()
        and p.name.startswith('kitchen20_') and p.name not in keep]
    write(FINAL/'cleanup_plan.json',dict(user_authorization='固定这一版本我最终版本。然后清除之前无用的实验记录',
        scope=str(BASE.relative_to(ROOT)),preserved_full=sorted(keep),eligible=items,
        frozen_sources_models_maps_radar_memory_wam_preserved=True,follow_symlinks=False))
    results=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(clean,item) for item in items]):results.append(future.result())
    receipt=dict(passed=all(r['finished'] for r in results),status='complete' if all(r['finished'] for r in results) else 'incomplete',
        cleaned_experiments=len(results),deleted_files=sum(r['deleted_files'] for r in results),
        deleted_directories=sum(r['deleted_directories'] for r in results),
        deleted_logical_bytes=sum(r['deleted_logical_bytes'] for r in results),results=results,
        preserved_full=sorted(keep),historical_scores_rewritten=False,source_code_removed=False,
        map_or_models_removed=False,radar_memory_wam_modified=False)
    write(FINAL/'cleanup_receipt.json',receipt)
    write(FINAL/'cleanup_progress.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('results','preserved_full')}),flush=True)

if __name__=='__main__':main()
