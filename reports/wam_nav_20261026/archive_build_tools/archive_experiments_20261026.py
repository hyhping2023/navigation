"""One-time, manifest-controlled WAM experiment consolidation.

prepare copies evidence and preserves checkpoints; cleanup is a separate explicit
operation and requires a completed report, its browser audit and the AGENTS index.
Neither operation traverses a directory symlink. Original training recordings and
the R16 project are outside the deletion allowlist.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import time
import zipfile
from pathlib import Path

ROOT = Path('/home/data/huangyehua/navigation')
WAM = ROOT / 'wam_nav'
REPORT = ROOT / 'reports/wam_nav_20261026'
EXTERNAL = Path('/home/data/huangyehua/navigation_training')
EXT_NAMES = ['wam_recollection1000_20261025', 'wam_lidar_token_research_20261025',
             'wam_lidar_multisample_analysis_20261025', 'lidar_fusion_smoke_20261025']
RESULT_ROOTS = [WAM / 'outputs'] + [EXTERNAL / n for n in EXT_NAMES]
CACHE_ROOTS = [WAM / 'data/features_pilot_v1', WAM / 'data/features_full_v1']
DATA_MOVES = {
    WAM / 'outputs/lidar_reverse_round3_20261026/recovery_data': WAM / 'data/recovery_round3_v1',
    WAM / 'outputs/lidar_recovery_history_round4_20261026/recovery_data': WAM / 'data/recovery_round4_v1',
    WAM / 'outputs/lidar_action_round2_20261025/train_visits': WAM / 'data/policy_visits_round2_train_v1',
}
EVIDENCE_FILES = [
    'assets_receipt.json', 'data_audit.json', 'readiness.json',
    'local_pilot_v1/result.json', 'local_full_v1/result.json',
    'local_full_v1/full_validation_before.json', 'local_full_v1/full_validation.json',
    'diagnosis_20261024/diagnosis.json', 'diagnosis_20261024/sampling.json',
    'diagnosis_20261024/rollout_diagnosis.json',
    'test_v76_test3_20261024_run1/summary.json',
    'test_v76_test3_recollection1000_20261025/summary.json',
    'recollection_20261024/execution_snapshot.json',
    'recollection_20261024/final_coverage_validation.json',
    'lidar_fusion_pilot_20261025/analysis.json',
    'lidar_fusion_pilot_20261025/closed_loop_val3/result.json',
    'lidar_fusion_pilot_20261025/offpolicy_probe.json',
    'lidar_fusion_pilot_20261025/proposal_audits.json',
    'lidar_action_round2_20261025/analysis.json',
    'lidar_reverse_round3_20261026/analysis.json',
    'lidar_recovery_history_round4_20261026/analysis.json',
    'lidar_recovery_history_round4_20261026/reverse_forensics/result.json',
    'fine_alignment_pilot_20261026/analysis.json',
    'fine_alignment_pilot_20261026/training_coverage_audit.json',
    'fine_alignment_pilot_20261026/validation_audit.json',
]


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def walk(root):
    if root.is_symlink():
        yield root
    elif root.exists():
        for base, dirs, files in os.walk(root, followlinks=False):
            for n in list(dirs):
                p = Path(base) / n
                if p.is_symlink():
                    dirs.remove(n)
                    yield p
            for n in files:
                yield Path(base) / n


def archive_name(p):
    if p.is_relative_to(WAM):
        return 'wam_nav/' + p.relative_to(WAM).as_posix()
    return 'navigation_training/' + p.relative_to(EXTERNAL).as_posix()


def protected_snapshot():
    paths = [ROOT / 'README.md', WAM / 'README.md', WAM / 'config/workflow.json']
    paths += list((ROOT / 'our_method/rgbnav').glob('*.py'))
    paths += list((ROOT / 'our_method/config').glob('*'))
    paths += list((WAM / 'config').glob('*.json'))
    for folder in ['kitchen_windows_v1', 'kitchen_recollection_train1000_v1']:
        p = WAM / 'data' / folder
        paths += [x for x in p.glob('*') if x.is_file()]
    return {str(p): sha(p) for p in paths if p.is_file()}


def prepare():
    REPORT.mkdir(parents=True, exist_ok=True)
    assert not (REPORT / 'archive_manifest.json').exists(), 'Already prepared'
    inventory = []
    all_files = []
    for root in RESULT_ROOTS + CACHE_ROOTS:
        for p in walk(root):
            s = p.lstat()
            inventory.append(dict(path=str(p), bytes=s.st_size, allocated_bytes=s.st_blocks * 512,
                device=s.st_dev, inode=s.st_ino, nlink=s.st_nlink,
                kind='symlink' if p.is_symlink() else 'file',
                target=os.readlink(p) if p.is_symlink() else None))
            if root in RESULT_ROOTS and not p.is_symlink():
                all_files.append(p)
    write(REPORT / 'inventory_before.json', inventory)
    curated = {n: json.loads((WAM / 'outputs' / n).read_text()) for n in EVIDENCE_FILES}
    full_result = EXTERNAL / EXT_NAMES[0] / 'training_run/full/result.json'
    curated['training_1000/result.json'] = json.loads(full_result.read_text())
    for p in (WAM / 'sources').glob('*.json'):
        if p.stat().st_size < 100_000:
            curated['sources/' + p.name] = json.loads(p.read_text())
    curated['data/supplement_manifest.json'] = json.loads((WAM / 'data/kitchen_recollection_train1000_v1/manifest.json').read_text())
    write(REPORT / 'evidence/curated_results.json', curated)
    history = []
    seen_html = {}
    for p in all_files:
        if p.suffix != '.html':
            continue
        digest = sha(p)
        if digest not in seen_html:
            dest = REPORT / 'history' / archive_name(p)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            assert sha(dest) == digest
            seen_html[digest] = dest
        history.append(dict(original=str(p), path=str(seen_html[digest].relative_to(REPORT)), sha256=digest))
    models = []
    for p in all_files:
        if p.suffix not in ('.pt', '.pth', '.safetensors'):
            continue
        rel = archive_name(p)
        if any(x in p.parts for x in ['smoke_data', 'overfit_gate', 'ddp_probe', 'lidar_fusion_smoke_20261025']):
            continue
        if p.name in ('last.pt', 'initial_policy.pt'):
            continue
        dest = WAM / 'weights/experiments_20261026' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(p)
        try:
            os.link(p, dest)
        except OSError:
            shutil.copy2(p, dest)
        assert sha(dest) == digest
        models.append(dict(original=str(p), path=str(dest), sha256=digest, bytes=p.stat().st_size))
        print('Preserved model', rel, flush=True)
    # Keep exact original source/metrics/commands plus trajectory arrays, but not
    # rendered frames, copied USD scenes, derived feature arrays or optimizer files.
    allowed = {'.json', '.jsonl', '.csv', '.log', '.txt', '.md', '.py', '.js', '.yaml', '.yml', '.toml', '.svg'}
    evidence = []
    excluded = []
    zip_path = REPORT / 'evidence/structured_evidence.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in all_files:
            if any(p.is_relative_to(d) for d in DATA_MOVES):
                continue
            selected = p.suffix in allowed or (p.suffix == '.npz' and
                (p.name in {'trajectory.npz', 'lidar_scans.npz', 'diagnosis.npz', 'sampling.npz'} or 'station_reference' in p.parts))
            if not selected:
                continue
            if p.stat().st_size > 32 * 1024**2 or p.name == 'index.json':
                excluded.append(dict(path=str(p), reason='derived index or oversized metadata; provenance retained in inventory'))
                continue
            name = archive_name(p)
            digest = sha(p)
            z.write(p, name)
            evidence.append(dict(original=str(p), member=name, sha256=digest, bytes=p.stat().st_size))
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        for x in evidence:
            assert hashlib.sha256(z.read(x['member'])).hexdigest() == x['sha256']
    manifest = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),
        history=history, models=models, structured_evidence=evidence,
        structured_zip_sha256=sha(zip_path), excluded_metadata=excluded,
        protected_before=protected_snapshot(),
        data_moves=[dict(original=str(a), path=str(b)) for a,b in DATA_MOVES.items()],
        deletion_roots=list(map(str, RESULT_ROOTS + CACHE_ROOTS)),
        policy='Delete experiment renders/caches/duplicate training states only after verified report and archives. Preserve source, original datasets, real train recovery recordings, final research checkpoints and model parent paths.')
    write(REPORT / 'archive_manifest.json', manifest)
    print(json.dumps(dict(prepared=True, files=len(inventory), models=len(models),
        reports=len(seen_html), evidence_files=len(evidence), zip_bytes=zip_path.stat().st_size)))


def cleanup():
    manifest = json.loads((REPORT / 'archive_manifest.json').read_text())
    qa = json.loads((REPORT / 'report_browser_validation.json').read_text())
    assert qa['passed']
    assert (REPORT / 'WAM_Nav_Experiment_Report.html').stat().st_size > 20_000
    assert 'reports/wam_nav_20261026/WAM_Nav_Experiment_Report.html' in (ROOT / 'AGENTS.md').read_text()
    assert sha(REPORT / 'evidence/structured_evidence.zip') == manifest['structured_zip_sha256']
    for x in manifest['models']:
        assert sha(Path(x['path'])) == x['sha256']
    for x in manifest.get('metadata_aliases', []):
        assert sha(Path(x['path'])) == x['sha256']
    for x in manifest['history']:
        assert sha(REPORT / x['path']) == x['sha256']
    # Atomic rename and immediate compatibility alias for real training data.
    moved = []
    for old, new in DATA_MOVES.items():
        assert old.is_dir() and not old.is_symlink() and not new.exists()
        old.rename(new)
        old.symlink_to(os.path.relpath(new, old.parent), target_is_directory=True)
        moved.append(dict(original=str(old), path=str(new)))
    preserved_paths = {str(p) for p in DATA_MOVES}
    # Each exact evaluated model remains usable at its original parent-chain path.
    for x in manifest['models']:
        old = Path(x['original'])
        old.unlink()
        old.symlink_to(os.path.relpath(Path(x['path']), old.parent))
        preserved_paths.add(str(old))
    for x in manifest.get('metadata_aliases', []):
        old = Path(x['original'])
        old.unlink()
        old.symlink_to(os.path.relpath(Path(x['path']), old.parent))
        preserved_paths.add(str(old))
    deleted_files = deleted_allocated = 0
    def prune(root):
        nonlocal deleted_files, deleted_allocated
        for p in list(root.iterdir()):
            if str(p) in preserved_paths:
                continue
            if p.is_symlink():
                p.unlink(); deleted_files += 1
            elif p.is_dir():
                prune(p)
                if not any(p.iterdir()): p.rmdir()
            else:
                s = p.stat(); deleted_allocated += s.st_blocks * 512
                p.unlink(); deleted_files += 1
    for root in RESULT_ROOTS + CACHE_ROOTS:
        # Strict allowlist, and never follow or resolve a mutable input path.
        assert str(root) in manifest['deletion_roots']
        assert not root.is_symlink()
        if root.exists():
            prune(root)
            if root != WAM / 'outputs' and not any(root.iterdir()):root.rmdir()
    after = {}
    # READMEs/workflow are intentionally updated to the canonical report.
    expected_edits = {str(ROOT / 'README.md'), str(WAM / 'README.md'), str(WAM / 'config/workflow.json')}
    for p, digest in manifest['protected_before'].items():
        if p not in expected_edits:
            after[p] = sha(Path(p)) == digest
    assert all(after.values())
    for x in manifest['models']:
        assert Path(x['original']).resolve() == Path(x['path']).resolve()
        assert sha(Path(x['original'])) == x['sha256']
    inventory = json.loads((REPORT / 'inventory_before.json').read_text())
    recovery_checks = 0
    for x in inventory:
        old = Path(x['path'])
        for source, destination in DATA_MOVES.items():
            if old.is_relative_to(source):
                new = destination / old.relative_to(source)
                s = new.lstat()
                assert (s.st_dev, s.st_ino, s.st_size) == (x['device'], x['inode'], x['bytes'])
                recovery_checks += 1
    r16_checks = {name: sha(ROOT / 'our_method' / name) == digest
                  for name, digest in manifest.get('R16_runtime_hashes', {}).items()}
    assert all(r16_checks.values()) and len(r16_checks) == 103
    write(REPORT / 'cleanup_receipt.json', dict(status='completed',
        completed_local=time.strftime('%Y-%m-%d %H:%M:%S'), deleted_entries=deleted_files,
        deleted_entries_allocated_bytes=deleted_allocated,
        allocation_note='Sum of unlinked file allocations, before deduplication of hardlinks; use disk_usage_before_after.json for actual tree savings.',
        data_moves=moved, preserved_model_count=len(manifest['models']),
        preserved_metadata_aliases=len(manifest.get('metadata_aliases', [])),
        recovery_recording_entries_verified_by_inode_and_size=recovery_checks,
        original_R16_runtime_checks=r16_checks,
        protected_files_unchanged=after, original_R16_and_split_checks_passed=all(after.values()),
        original_training_batches_untouched=True,
        historical_raw_evaluation_frames_retained=False,
        historical_video_reports_retained=True))
    print('Cleanup completed', deleted_files, 'entries', flush=True)


if __name__ == '__main__':
    a=argparse.ArgumentParser();a.add_argument('operation', choices=['prepare','cleanup'])
    args=a.parse_args()
    prepare() if args.operation == 'prepare' else cleanup()
