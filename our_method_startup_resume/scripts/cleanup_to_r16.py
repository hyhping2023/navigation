"""Consolidate this project to R16; never follow resource symlinks."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil

PROJECT = Path(__file__).resolve().parents[1]
KEPT_OUTPUTS = {
    'README.md', 'development_v76_three_stage096_r16_20261024',
    'test_v76_r16_three_stage_10_20261024', 'v76_checks_r16_20261024',
    'r16_finalization_20261024',
}
KEPT_CONFIGS = {'method.json', 'method_r16_final.json',
                'method_v76_three_stage_r16.json', 'c1_self_occlusion.json'}


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def inventory(path):
    files = size = 0
    if path.is_symlink() or path.is_file():
        return dict(files=1, bytes=path.lstat().st_size)
    for directory, dirs, names in os.walk(path, followlinks=False):
        for name in names:
            p = Path(directory) / name
            files += 1; size += p.lstat().st_size
        for name in list(dirs):
            p = Path(directory) / name
            if p.is_symlink():
                files += 1; size += p.lstat().st_size; dirs.remove(name)
    return dict(files=files, bytes=size)


def kept_scripts(kept_tests):
    scripts = {p.name:p for p in (PROJECT/'scripts').glob('*.py')}
    selected = {'run_r16_test10.py', 'cleanup_to_r16.py', 'finalize_axis_retest.py',
                'replay_ray_refinement.py', 'download_sam31.py',
                'audit_curved_paths.py', 'check_report.js', 'setup.sh'}
    scan = [*(PROJECT/'r16_tools').glob('*.py'),
            *(PROJECT/'rgbnav').glob('*.py'),
            *(PROJECT/'tests'/n for n in kept_tests)]
    scanned = set()
    while scan:
        path = scan.pop()
        if path in scanned: continue
        scanned.add(path); s = path.read_text()
        # Include both imported modules and subprocess script filenames.
        references = set(re.findall(r'\b([A-Za-z_]\w*\.py)\b', s))
        for node in ast.walk(ast.parse(s)):
            if isinstance(node, ast.ImportFrom) and node.module:
                references.add(node.module.split('.')[-1]+'.py')
                references.update(n.name+'.py' for n in node.names)
            if isinstance(node, ast.Import):
                references.update(n.name.split('.')[-1]+'.py' for n in node.names)
        for name in references:
            if name in scripts and name not in selected:
                selected.add(name); scan.append(scripts[name])
    # Seed scripts must also have their recursive dependencies inspected.
    added = [scripts[n] for n in selected if n in scripts and scripts[n] not in scanned]
    if added:
        while added:
            path=added.pop()
            if path in scanned: continue
            scanned.add(path);s=path.read_text()
            names=set(re.findall(r'\b([A-Za-z_]\w*\.py)\b',s))
            for n in ast.walk(ast.parse(s)):
                if isinstance(n,ast.ImportFrom) and n.module:
                    names.add(n.module.split('.')[-1]+'.py')
                    names.update(alias.name+'.py' for alias in n.names)
            for name in names:
                if name in scripts:
                    selected.add(name)
                    if scripts[name] not in scanned:added.append(scripts[name])
    return selected


def guarded(relative):
    p = PROJECT/relative
    if p.parent == PROJECT/'outputs':
        return p.name not in KEPT_OUTPUTS and p.name not in ('.','..')
    if p.parent == PROJECT/'config': return p.name not in KEPT_CONFIGS
    if p.parent == PROJECT/'tests': return p.name.startswith('test_') and p.suffix == '.py'
    if p.parent == PROJECT/'scripts': return p.name != 'cleanup_to_r16.py'
    if p.parent == PROJECT/'run': return p.name != 'current_task_state.json' and 'r16' not in p.name.lower()
    return relative in {'versions','experiments','experimental','research','depth_benchmark',
                       'tests/fixtures/recorded_maps/parking_geometry_loss'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true')
    p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if not 1<=a.workers<=16:raise ValueError('Use 1 to 16 independent directory workers')
    planfile=PROJECT/'docs/r16_cleanup_plan.json';receiptfile=PROJECT/'docs/r16_cleanup_receipt.json'
    if PROJECT.name!='our_method' or any((PROJECT/n).is_symlink() for n in ('outputs','config','tests','scripts','run')):
        raise RuntimeError('Unexpected project layout')
    if not a.apply:
        working=json.loads((PROJECT/'docs/r16_consolidation_working.json').read_text())
        tests=set(working['retained_tests']);scripts=kept_scripts(tests)
        targets=[p for p in (PROJECT/'outputs').iterdir() if p.name not in KEPT_OUTPUTS]
        targets += [p for p in (PROJECT/'config').iterdir() if p.is_file() and p.name not in KEPT_CONFIGS]
        targets += [p for p in (PROJECT/'tests').glob('test_*.py') if p.name not in tests]
        targets += [p for p in (PROJECT/'scripts').iterdir() if p.is_file() and p.name not in scripts]
        targets += [p for p in (PROJECT/'run').iterdir() if p.is_file() and p.name!='current_task_state.json' and 'r16' not in p.name.lower()]
        targets += [PROJECT/n for n in ('versions','experiments','experimental','research','depth_benchmark','tests/fixtures/recorded_maps/parking_geometry_loss')]
        targets=[p for p in targets if p.exists() or p.is_symlink()]
        def record(p):
            rel=str(p.relative_to(PROJECT));assert guarded(rel)
            return dict(path=rel,**inventory(p))
        with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(record,targets))
        plan=dict(project=str(PROJECT),created_at_utc=datetime.now(timezone.utc).isoformat(),
            scope='our_method only: non-R16 results/configs/experiments/snapshots/entrypoints and obsolete tests',
            protected='R16 reports/raw trajectories/frozen snapshots; all rgbnav runtime sources; shared weights/third_party/.venv/assets; datasets and sibling projects',
            kept_outputs=sorted(KEPT_OUTPUTS),kept_configs=sorted(KEPT_CONFIGS),kept_scripts=sorted(scripts),kept_tests=sorted(tests),
            delete=records,delete_entries=len(records),delete_files=sum(r['files'] for r in records),delete_bytes=sum(r['bytes'] for r in records))
        save(planfile,plan)
        print(json.dumps({k:v for k,v in plan.items() if k in ('delete_entries','delete_files','delete_bytes','kept_outputs')}),flush=True)
        return
    plan=json.loads(planfile.read_text());assert plan['project']==str(PROJECT)
    receipt=json.loads(receiptfile.read_text()) if receiptfile.exists() else dict(plan,applied=False,removed=[],failed=[])
    assert receipt['delete']==plan['delete']
    if receipt['applied']:raise RuntimeError('Already completed')
    for item in plan['delete']:
        if not guarded(item['path']):raise RuntimeError('Protected path in plan: '+item['path'])
    pending=[r for r in plan['delete'] if r['path'] not in receipt['removed']];receipt['failed']=[]
    def remove(item):
        target=PROJECT/item['path']
        try:
            if target.is_symlink() or target.is_file():target.unlink()
            elif target.exists():shutil.rmtree(target)
            return item['path'],None
        except OSError as e:return item['path'],str(e)
    receipt['directory_workers']=a.workers
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(remove,r) for r in pending]
        for f in as_completed(futures):
            name,error=f.result()
            if error:receipt['failed'].append(dict(path=name,error=error))
            else:receipt['removed'].append(name)
            save(receiptfile,receipt)
    receipt.update(applied=not receipt['failed'],completed_at_utc=datetime.now(timezone.utc).isoformat())
    save(receiptfile,receipt)
    print(dict(applied=receipt['applied'],removed_entries=len(receipt['removed']),deleted_bytes=plan['delete_bytes'],failed=receipt['failed']),flush=True)
    if receipt['failed']:raise SystemExit(1)


if __name__=='__main__':main()
