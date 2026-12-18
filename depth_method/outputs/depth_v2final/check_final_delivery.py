"""Post-deletion validation of the sole final entry and retained direct evidence."""
from pathlib import Path
import datetime,hashlib,json,subprocess,sys,xml.etree.ElementTree as ET
F=Path(__file__).resolve().parent;R=F.parents[2];D=R/'depth_method';REL=D/'releases/rgbd-v2final'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as s:
        for b in iter(lambda:s.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
cleanup=read(F/'cleanup_receipt.json');assert cleanup['status']=='complete',cleanup
plan=read(F/'cleanup_plan.json');targets=plan['targets']+plan['retired_registrations']
assert all(not (R/a['path']).exists() and not (R/a['path']).is_symlink() for a in targets)
assert sorted(p.name for p in (D/'outputs').iterdir())==['depth_v2final']
assert not list((D/'run').iterdir())
assert sorted(p.name for p in D.glob('*selection*.json'))==['development_selection.json','final_selection.json','stage2_navigation_selection.json']
check=subprocess.run([sys.executable,str(D/'scripts/run_v2final.py'),'--mode','verify'],capture_output=True,text=True,cwd=R)
assert check.returncode==0,check.stderr
sys.path[:0]=[str(D/'scripts'),str(D)]
from run_nav3d_development import protected_assets
protected=protected_assets();assert protected['passed']
# All retained video/images are checked against the pre-cleanup original
# inventory. Huge raw depth arrays remain inherited evidence, not new replay.
v=F/'evidence/v18';inventory={row['path']:row for row in read(v/'final_artifact_inventory.json')['files']}
verified=[]
for i in range(1,4):
    prefix=f'door_cold_start_09__trial_{i:02d}'
    names=[f'media/{prefix}.mp4',*[prefix+s for s in ['_camera_points.png','_staging_map.png','_obstacles.png']],
        f'run_{i:02d}/native/door_cold_start_09/result.json',f'run_{i:02d}/native/door_cold_start_09/scoring_eval_only.json']
    for name in names:
        if name not in inventory:raise ValueError('Expected direct original evidence: '+name)
        assert sha(v/name)==inventory[name]['sha256'],name
        verified.append(name)
runtime=read(F/'evidence/runtime_v2/full_engineering_gate.json')
assert runtime['passed']==1556 and runtime['total']==1557 and not runtime['all_checks_passed']
assert read(F/'browser_validation.json')['passed']
suite=ET.parse(F/'postcleanup_checks.xml').getroot();tests=suite.findall('testsuite')
count=sum(int(s.attrib['tests']) for s in tests);errors=sum(int(s.attrib['failures'])+int(s.attrib['errors']) for s in tests)
assert count==65 and errors==0,(count,errors)
source=read(REL/'source_sha256.json');original=read(REL/'original_v18_source_sha256.json')
assert [p for p,h in source.items() if h!=original[p]]==['depth_method/scripts/launch_femto_nav3d.py']
release=read(REL/'release.json');selection=read(D/'final_selection.json')
delivery=dict(status='complete',selected_version='rgbd-v2final',policy_revision=selection['policy_revision'],
    source_files=len(source),navigation_algorithm_changed=False,parameters_changed=False,
    only_capsule_change='Launcher input path relocation; original scene content unchanged',
    entry='depth_method/scripts/run_v2final.py',entry_sha256=sha(D/'scripts/run_v2final.py'),
    final_selection_sha256=sha(D/'final_selection.json'),release_manifest_sha256=sha(REL/'release.json'),
    source_manifest_sha256=sha(REL/'source_sha256.json'),summary='depth_method/outputs/depth_v2final/index.html',summary_sha256=sha(F/'index.html'),
    cleanup_targets_verified_absent=len(targets),remaining_output_entries=['depth_v2final'],
    inherited_known_case_trials=3,inherited_known_case_strict=3,distinct_known_cases=1,
    postcleanup_relevant_checks_passed=count,retained_video_image_score_files_verified=len(verified),
    direct_evidence_original_hashes_verified=verified,protected_assets=protected,
    browser_passed=True,retained_failed_runtime_gate='1556/1557',
    new_native_navigation_runs=0,new_model_calls=0,full36_accepted=False,hardware_accepted=False,real_time_accepted=False,
    raw_depth_payloads_rehashed_or_replayed_this_turn=False,
    completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
write(F/'delivery_receipt.json',delivery)
write(F/'critical_file_integrity.json',dict(source=source,entry_sha256=delivery['entry_sha256'],
    final_selection_sha256=delivery['final_selection_sha256'],release_manifest_sha256=delivery['release_manifest_sha256'],
    summary_sha256=delivery['summary_sha256'],retained_direct_evidence=verified,
    scope='Final capsule348 sources and18direct media/image/score files, not every retained historical raw frame'))
print(json.dumps(delivery,ensure_ascii=False))
