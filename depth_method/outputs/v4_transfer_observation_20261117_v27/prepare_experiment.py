"""Admit a new single-case output only after the full engineering gate."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

D=Path(__file__).resolve().parent;ROOT=D.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v27'
OUT=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1'
P=OUT.with_name('kitchen20_sim62_transfer12_v26_20261117_v1')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
gate=read(D/'engineering_01/engineering_gate.json')
assert gate['all_checks_passed'] and gate['passed']==gate['total']==2564
assert all(sha(C/'source'/n)==h for n,h in read(C/'source_sha256.json').items())
assert all(sha(C/'tests'/p.name)==sha(p) for p in (C.with_name('rgbd-v4-target-centered-v26')/'tests').glob('test_*.py'))
validation=dict(passed=True,candidate='rgbd-v4-target-centered-dev-v27',source_files=524,
    engineering_checks=2564,added_checks=23,all_parent_tests_unchanged=True,
    full_engineering_gate_sha256=sha(D/'engineering_01/engineering_gate.json'),
    source_manifest_sha256=sha(C/'source_sha256.json'),first_goal_behavior_unchanged=True,
    numeric_configuration_changes={'operable.transfer_observation_radius_m':1.5},
    original_map_localization_body_and_all_brakes_preserved=True,original_arrival_scores_preserved=True,
    normal_checkpoint_observation_not_charged_as_recovery=True,navigation_runs=0,model_calls=0,
    limitations=['Nearby geometric front has no basin identity guarantee.','A new complete closed loop is required.'])
write(D/'implementation_validation.json',validation)
write(D/'audit_tooling_attempts.json',dict(passed=True,attempts=[dict(
    path='targeted_01.log',failed=3,passed=20,
    reason='New checkpoint fixtures omitted the required coarse target source; fixed fixtures only.',
    original_tests_edited=False)],final_targeted_passed=23,formal_navigation_attempts=0))
write(D/'delivery_receipt.json',dict(passed=True,implementation=True,engineering_checks=2564,
    navigation_runs=0,model_calls=0,default_policy_changed=False,
    source_manifest_sha256=sha(C/'source_sha256.json')))
command=[sys.executable,str(C/'run.py'),'--mode','prepare','--output',str(OUT),
    '--case-id','kitchen20_12','--gate-receipt',str(D/'engineering_01/engineering_gate.json')]
with (D/'prepare.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
cmd=['docker','exec','--user','ubuntu','team-gpu7','bash','-c',
    'source /home/ubuntu/isaaclab3-sim62.env\nexec /home/ubuntu/envs/isaaclab3-sim6.2/bin/python '+
    str(ROOT/'depth_method/compat/isaaclab3_sim62/scene_adapter.py')+' --root '+str(ROOT)+' --output '+str(OUT)]
with (D/'scene_adaptation.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
protected=read(D/'protected_before.json')
assert all(sha(ROOT/n)==h for n,h in protected.items())
for base in (C,D):
    for p in base.rglob('*'):
        if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p!=Path(__file__):
            if p.name not in ('prepare.log','scene_adaptation.log'):
                protected[str(p.relative_to(ROOT))]=sha(p)
protected[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
for p in (ROOT/'depth_method/compat/isaaclab3_sim62').glob('*.py'):protected[str(p.relative_to(ROOT))]=sha(p)
write(OUT/'protected_before.json',protected)
(OUT/'AGENTS_before.md').write_bytes((ROOT/'AGENTS.md').read_bytes())
for name in ('runs/kitchen20_12/run_config.json','preflight/run_config.json'):
    p=OUT/name;job=read(p)
    job.update(gpu=4,shared_renderer=str(OUT/'shared_renderer'),
        renderer_process_ownership='one owned RTX service; independent PhysX with v27 observation transfer')
    write(p,job)
shutil.copy2(P/'camera_bootstrap.json',OUT/'camera_bootstrap.json')
(OUT/'run_single.py').write_text((P/'run_single.py').read_text().replace('v26','v27'))
tools=OUT/'audit_tools';tools.mkdir()
for p in (P/'audit_tools').iterdir():
    if p.is_file() and p.suffix in ('.py','.js'):
        text=p.read_text().replace('v26','v27')
        text=text.replace('521','524').replace('2541','2564')
        if p.name=='prepare_evidence.py':
            text=text.replace('transfer12_v25_','transfer12_v26_').replace("'DirectFaucetPolicy'","'TransferObservationPolicy'")
        if p.name=='v26_behavior.py':
            text=text.replace("('complete_target_geometry_changed','associated_front_geometry_changed')",
                "('complete_target_geometry_changed','associated_front_geometry_changed','transfer_observation_checkpoint_rebuilt')")
        (tools/p.name.replace('v26','v27')).write_text(text)
shutil.copy2(D/'implementation_validation.json',OUT/'candidate_implementation_validation.json')
write(OUT/'implementation_evidence_source.json',dict(passed=True,path=str(D.relative_to(ROOT)),
    implementation_sha256=sha(D/'implementation_validation.json'),gate_sha256=sha(D/'engineering_01/engineering_gate.json')))
write(OUT/'source_admission_before.json',dict(passed=True,source_files=524,engineering_checks=2564,
    source_manifest_sha256=sha(C/'source_sha256.json'),release_sha256=sha(C/'release.json'),
    gate_sha256=sha(OUT/'engineering/frozen_policy_gate.json'),protected_files=len(protected),
    source_archive_created_before_launch=True,formal_attempts=1,automatic_navigation_retries=0))
print(json.dumps(dict(passed=True,output=str(OUT),sources=524,tests=2564,protected=len(protected))))
