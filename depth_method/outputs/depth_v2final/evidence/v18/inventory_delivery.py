"""Final inventory; raw immutable hashes retain completed replay provenance."""
from pathlib import Path
import os,json,hashlib,datetime
H=Path(__file__).resolve().parent;cache={}
for index in [1,2,3]:
    run=H/f'run_{index:02d}'
    assert json.loads((run/'completion_receipt.json').read_text())['all_safety_replays_passed']
    assert json.loads((run/'validation_final.json').read_text())['passed']
    for receipt in run.glob('*_lease_replay_inputs.json'):
        data=json.loads(receipt.read_text());stamp=receipt.stat().st_mtime_ns
        for relative,digest in data['inputs'].items():cache[str(Path(run.name)/relative)]=(digest,str(receipt.relative_to(H)),stamp)
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):digest.update(chunk)
    return digest.hexdigest()
entries=[];links=[]
for folder,dirs,files in os.walk(H,followlinks=False):
    parent=Path(folder);dirs[:]=[d for d in dirs if d!='__pycache__']
    for name in dirs+files:
        p=parent/name
        if p.is_symlink():links.append(dict(path=str(p.relative_to(H)),target=os.readlink(p)))
    for name in files:
        p=parent/name;relative=str(p.relative_to(H))
        if p.is_symlink() or name in ['final_artifact_inventory.json','inventory.log'] or name.endswith('.pyc'):continue
        before=p.stat();cached=cache.get(relative)
        if cached and before.st_mtime_ns<=cached[2]:digest,origin,_=cached;method='completed_causal_replay_input_manifest'
        else:digest=sha(p);origin=None;method='read_at_inventory'
        after=p.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),relative
        entries.append(dict(path=relative,bytes=before.st_size,mtime_ns=before.st_mtime_ns,sha256=digest,
            hash_method=method,hash_provenance=origin))
result=dict(files=entries,symlinks=links,file_count=len(entries),total_bytes=sum(x['bytes'] for x in entries),
    reused_completed_replay_hashes=sum(x['hash_method']!='read_at_inventory' for x in entries),
    symlinks_not_traversed=True,excluded=['this inventory','inventory.log','__pycache__','*.pyc'],
    raw_input_hashes_not_reread_at_inventory=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(H/'final_artifact_inventory.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['file_count','total_bytes','reused_completed_replay_hashes']}),flush=True)
