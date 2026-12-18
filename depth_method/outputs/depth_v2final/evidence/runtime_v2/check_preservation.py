"""Verify defaults, protected releases and retained old authoritative evidence."""
from pathlib import Path
import hashlib,json,sys
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path.insert(0,str(R/'depth_method/scripts'))
from run_nav3d_development import protected_assets
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
groups={};errors=[]
manifests={
    'old_authoritative_files':'depth_method/outputs/depth_v2_door_stability_20261106_v3/previous_evidence_sha256.json',
    'earlier_authoritative_files':'depth_method/outputs/depth_v2_sink_precision_20261106_v14/previous_evidence_sha256.json',
    'default_registrations':'depth_method/outputs/depth_v2_recovery_20261105_v1/default_registration_before_sha256.json',
    'stable_v18_core':'depth_method/outputs/depth_v2_crosscase_20261106_v18_v1/retained_v18_core_evidence_sha256.json',
    'retained_runtime_and_v18_core':str((H/'retained_core_sha256.json').relative_to(R)),
}
for group,name in manifests.items():
    files=json.loads((R/name).read_text());groups[group]=len(files)
    errors.extend(p for p,s in files.items() if sha(R/p)!=s)
prior=json.loads((R/'depth_method/outputs/depth_v2_recovery_20261105_v1/old_evidence_preservation.json').read_text())
base=R/'depth_method/outputs/depth_v2_staged_batch_20261105_v1'
for row in prior['checked']:
    if sha(base/row['path'])!=row['sha256']:errors.append(str(base/row['path']))
groups['old_batch_files']=len(prior['checked'])
stable=R/'depth_method/outputs/depth_v2_arrival_region_20261106_v18'
receipt=json.loads((stable/'delivery_receipt.json').read_text())
for name,key in [('Stability_Summary.html','report_sha256'),('Staged_Approach_Report.html','full_report_sha256')]:
    if sha(stable/name)!=receipt[key]:errors.append(str(stable/name))
groups['stable_v18_report_files']=2
metadata=[]
for directory in ['depth_v2_runtime_latency_20261106_v1','depth_v2_arrival_region_20261106_v18']:
    root=R/'depth_method/outputs'/directory
    inventory=json.loads((root/'final_artifact_inventory.json').read_text())
    changed=[]
    for row in inventory['files']:
        p=root/row['path']
        if not p.is_file() or (p.stat().st_size,p.stat().st_mtime_ns)!=(row['bytes'],row['mtime_ns']):changed.append(row['path'])
    for row in inventory.get('symlinks',[]):
        p=root/row['path']
        if not p.is_symlink() or str(p.readlink())!=row['target']:changed.append(row['path'])
    metadata.append(dict(directory=directory,files=len(inventory['files']),passed=not changed,changed=changed,
        scope='Original inventory size/mtime and symlink targets; not a new full payload hash'))
    errors.extend(directory+'/'+p for p in changed)
(H/'retained_inventory_metadata_check.json').write_text(json.dumps(metadata,indent=2)+'\n')
result=dict(passed=not errors,**groups,protected_assets=protected_assets(),errors=errors)
(H/'preservation_final.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result));assert result['passed']
