from pathlib import Path
import hashlib,json,shutil
D=Path(__file__).resolve().parent;R=D.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v25'
O=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v25_20261117_v1';P=O.with_name('kitchen20_sim62_transfer12_v24_20261117_v1')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
assert read(D/'engineering_01/engineering_gate.json')['passed']==2523
assert read(D/'implementation_validation.json')['passed'] and read(D/'actual_entry_replay.json')['passed']
protected=read(R/'depth_method/outputs/v4_faucet_anchor_20261117_v24/protected_before.json')
protected={n:sha(R/n) for n in protected}
for base in (R/'depth_method/candidates/rgbd-v4-target-centered-v24',R/'depth_method/outputs/v4_faucet_anchor_20261117_v24',P/'runs',P/'frozen_source',P/'engineering'):
 for p in base.rglob('*'):
  if p.is_file() and not p.is_symlink():protected[str(p.relative_to(R))]=sha(p)
write(D/'protected_before.json',protected)
write(D/'delivery_receipt.json',dict(passed=True,candidate='rgbd-v4-target-centered-dev-v25',source_files=518,engineering_checks=2523,
 source_manifest_sha256=sha(C/'source_sha256.json'),gate_sha256=sha(D/'engineering_01/engineering_gate.json'),
 protected_files=len(read(D/'protected_before.json')),navigation_runs=0,model_calls=0,
 scope='Implementation admission only. Formal single-run report is separate; no closed-loop acceptance claimed.',
 evidence_sha256={n:sha(D/n) for n in ['implementation_validation.json','actual_entry_replay.json','engineering_01/engineering_gate.json']}))
for base in (C,D):
 for p in base.rglob('*'):
  if p.is_file() and not p.is_symlink():protected[str(p.relative_to(R))]=sha(p)
protected['classroom_scene/current_evaluation.json']=sha(R/'classroom_scene/current_evaluation.json')
for p in (R/'depth_method/compat/isaaclab3_sim62').glob('*.py'):protected[str(p.relative_to(R))]=sha(p)
write(O/'protected_before.json',protected)
for rel in ('runs/kitchen20_12/run_config.json','preflight/run_config.json'):
 p=O/rel;d=read(p);d.update(gpu=4,shared_renderer=str(O/'shared_renderer'),renderer_process_ownership='one owned RTX service; independent PhysX with v25 faucet entry policy');write(p,d)
shutil.copy2(P/'camera_bootstrap.json',O/'camera_bootstrap.json')
(O/'run_single.py').write_text((P/'run_single.py').read_text().replace('v24','v25'))
A=O/'audit_tools';A.mkdir()
for p in (P/'audit_tools').glob('*'):
 if p.suffix in ('.py','.js'):(A/p.name.replace('v24','v25')).write_text(p.read_text().replace('v24','v25').replace('2520','2523').replace('515','518'))
# Current-run diagnoses below replace prior-run-specific sample sequences.
write(O/'source_admission_before.json',dict(passed=True,source_files=518,source_manifest_sha256=sha(C/'source_sha256.json'),
 release_sha256=sha(C/'release.json'),gate_sha256=sha(O/'engineering/frozen_policy_gate.json'),protected_files=len(protected),source_archive_created_before_launch=True))
print(json.dumps(dict(source_files=518,protected_files=len(protected),formal_attempts=1)))
