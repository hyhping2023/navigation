"""Freeze delivery artifacts and independently verify source/registration hashes."""
from pathlib import Path
import datetime,hashlib,json,os
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
receipt=read(H/'delivery_receipt.json');sources=read(H/'engineering_source_sha256.json')
assert all(sha(R/p)==s and sha(H/'engineering_source_snapshot'/p)==s for p,s in sources.items())
assert sha(R/receipt['registry'])==receipt['registry_sha256']
assert sha(R/receipt['report'])==receipt['report_sha256']
assert all(sha(R/p)==s for p,s in read(H/'parallel_projection_source_sha256.json').items())
replay=read(H/'full_paired_map_replay.json');assert replay['passed']
assert sum(t['frames'] for t in replay['trials'])==2581
assert sum(t['native_snapshot_checks'] for t in replay['trials'])==520
for name in ['preservation_final.json','browser_validation.json','manual_review.json','owned_process_quiescence.json']:
    assert read(H/name)['passed'],name
assert all(r['passed'] for r in read(H/'retained_inventory_metadata_check.json'))
# All recorded local IPC services must have stopped; inspect only our exact paths.
locations=set()
for p in H.rglob('ipc_location.json'):
    value=read(p)
    if value.get('path'):locations.add(value['path'])
active=[]
for p in Path('/proc').iterdir():
    if not p.name.isdecimal():continue
    try:
        if p.stat().st_uid!=os.getuid():continue
        args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
        if '--folder' in args and args[args.index('--folder')+1] in locations:active.append(int(p.name))
    except (OSError,ValueError,IndexError):continue
assert not active,active
exclude={'final_artifact_inventory.json','delivery_final_checks.json'};files=[];links=[]
for p in sorted(H.rglob('*')):
    if '__pycache__' in p.parts:continue
    rel=str(p.relative_to(H))
    if p.is_symlink():links.append(dict(path=rel,target=os.readlink(p)));continue
    if not p.is_file() or rel in exclude:continue
    st=p.stat();files.append(dict(path=rel,bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(p)))
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
inventory=dict(files=files,symlinks=links,file_count=len(files),total_bytes=sum(f['bytes'] for f in files),
    excluded=sorted(exclude)+['**/__pycache__/**'],symlink_directories_not_traversed=True,created_utc=now)
(H/'final_artifact_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
result=dict(passed=True,source_files=len(sources),runtime_source_files=sum(not p.startswith('depth_method/tests/') for p in sources),
    test_source_files=sum(p.startswith('depth_method/tests/') for p in sources),
    paired_sources_current=True,replay_frames=2581,saved_maps=520,source_snapshot_matches_current=True,
    preservation_passed=True,browser_manual_passed=True,all_owned_recorded_processes_exited=True,
    new_native_navigation=0,new_model_calls=0,zero_native_attempts=8,real_time_accepted=False,
    engineering_passed=receipt['engineering_passed'],engineering_total=receipt['engineering_total'],
    inventory_files=len(files),inventory_bytes=inventory['total_bytes'],checked_utc=now)
(H/'delivery_final_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
