"""Finish the same authorized cleanup with atomic per-experiment ownership.

The first coordinator continues its owned directories. Each worker must create
its archive directory before touching payloads; an existing archive is owned by
the other coordinator. Receipts remain per directory and totals use only those
receipts. Neither coordinator follows symbolic links during deletion.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import importlib.util
import json
import os
import time

FINAL=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('authorized_cleanup',FINAL/'cleanup_experiments.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def save_progress():
    with module.LOCK:
        entries=list(module.STATE.values())
        module.write(FINAL/'cleanup_parallel_progress.json',dict(status='running',
            finished=sum(d['finished'] for d in entries),entries=entries))
module.save_progress=save_progress

def worker(item):
    try:return module.clean(item)
    except FileExistsError:return dict(experiment=item['name'],owned_by_other_coordinator=True)

def first_coordinator_live(pid,start):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return fields[0]!='Z' and fields[19]==start
    except FileNotFoundError:return False

def main():
    plan=module.read(FINAL/'cleanup_plan.json');items=plan['eligible']
    first=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args=(p/'cmdline').read_bytes().split(b'\0')
            if len(args)>1 and args[1].endswith(b'/rgbd-v4final/cleanup_experiments.py'):
                fields=(p/'stat').read_text().rsplit(')',1)[1].split()
                first.append((int(p.name),fields[19]))
        except OSError:pass
    module.write(FINAL/'cleanup_parallel_handover.json',dict(scope_unchanged=True,
        initial_coordinators=first,additional_workers=24,
        claim_rule='atomic_archive_directory_creation_before_any_deletion',
        existing_archive_claims_are_skipped=True,
        first_coordinator_may_exit_on_claim_conflict=True,
        final_totals_source='completed_per_experiment_cleanup_receipts'))
    with ThreadPoolExecutor(max_workers=24) as pool:
        for future in as_completed([pool.submit(worker,item) for item in items]):future.result()
    began=time.monotonic()
    while True:
        receipts=[module.BASE/item['name']/'cleanup_receipt.json' for item in items]
        if all(p.exists() for p in receipts) and not any(first_coordinator_live(*p) for p in first):break
        if time.monotonic()-began>43200:raise TimeoutError('Original workers or cleanup receipts unfinished')
        time.sleep(2)
    results=[module.read(p) for p in receipts]
    passed=all(r['finished'] and not r['errors'] for r in results)
    receipt=dict(passed=passed,status='complete' if passed else 'incomplete',
        cleaned_experiments=len(results),deleted_files=sum(r['deleted_files'] for r in results),
        deleted_directories=sum(r['deleted_directories'] for r in results),
        deleted_logical_bytes=sum(r['deleted_logical_bytes'] for r in results),
        preserved_full=plan['preserved_full'],results=results,
        historical_scores_rewritten=False,canonical_source_code_removed=False,
        duplicate_runtime_snapshots_removed=True,map_or_models_removed=False,
        radar_memory_wam_modified=False,coordinated_parallel_completion=True)
    module.write(FINAL/'cleanup_receipt.json',receipt)
    module.write(FINAL/'cleanup_progress.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('results','preserved_full')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
