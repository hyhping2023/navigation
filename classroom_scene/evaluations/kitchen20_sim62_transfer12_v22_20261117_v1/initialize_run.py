from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
O=Path(__file__).resolve().parent;R=O.parents[2];P=O.with_name('kitchen20_sim62_transfer12_v21_20261117_v1');C=R/'depth_method/candidates/rgbd-v4-target-centered-v22';D=R/'depth_method/outputs/v4_observation_episode_20261117_v22'
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
assert read(D/'delivery_receipt.json')['passed']
protected=read(D/'protected_before.json')
assert all(sha(R/n)==h for n,h in protected.items())
for base in [C,D]:
 for p in base.rglob('*'):
  if p.is_file() and not p.is_symlink():protected[str(p.relative_to(R))]=sha(p)
protected['classroom_scene/current_evaluation.json']=sha(R/'classroom_scene/current_evaluation.json')
for p in (R/'depth_method/compat/isaaclab3_sim62').glob('*.py'):protected[str(p.relative_to(R))]=sha(p)
write(O/'protected_before.json',protected)
for relative in ['runs/kitchen20_12/run_config.json','preflight/run_config.json']:
 p=O/relative;d=read(p);d.update(gpu=4,shared_renderer=str(O/'shared_renderer'),renderer_process_ownership='one owned RTX service; case owns independent PhysX and v22 policy');write(p,d)
shutil.copy2(P/'camera_bootstrap.json',O/'camera_bootstrap.json')
(O/'run_single.py').write_text((P/'run_single.py').read_text().replace('v21','v22'))
A=O/'audit_tools';A.mkdir()
for p in (P/'audit_tools').glob('*'):
 if p.suffix in ['.py','.js']:(A/p.name.replace('v21','v22')).write_text(p.read_text().replace('v21','v22').replace('2434','2469').replace('502','506'))
source=read(O/'frozen_source_sha256.json');assert len(source)==506
assert all(sha(C/'source'/n)==sha(O/'frozen_source'/n)==sha(O/'runs/kitchen20_12/source_snapshot'/n)==h for n,h in source.items())
write(O/'source_admission_before.json',dict(passed=True,time_utc=datetime.now(timezone.utc).isoformat(),source_files=len(source),source_manifest_sha256=sha(C/'source_sha256.json'),release_sha256=sha(C/'release.json'),gate_sha256=sha(O/'engineering/frozen_policy_gate.json'),protected_files=len(protected),runtime_tools_sha256={str(p.relative_to(R)):sha(p) for p in [O/'run_single.py',C/'run_sim62.py',*list((R/'depth_method/compat/isaaclab3_sim62').glob('*.py'))]},source_archive_created_before_launch=True))
print(json.dumps(dict(protected_files=len(protected),source_files=len(source),formal_attempts=1)))
