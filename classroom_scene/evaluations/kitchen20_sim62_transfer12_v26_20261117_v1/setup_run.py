"""Prepare exactly one new v26 continuous run with the current registration."""
from pathlib import Path
import hashlib
import json
import shutil

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
PRIOR=OUT.with_name('kitchen20_sim62_transfer12_v25_20261117_v1')
CANDIDATE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v26'
IMPLEMENTATION=ROOT/'depth_method/outputs/v4_direct_faucet_20261117_v26'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

assert read(IMPLEMENTATION/'delivery_receipt.json')['passed']
gate=read(IMPLEMENTATION/'engineering_01/engineering_gate.json')
assert gate['all_checks_passed'] and gate['passed']==gate['total']==2541
assert len(read(OUT/'frozen_source_sha256.json'))==521
protected=read(IMPLEMENTATION/'protected_before.json')
protected={name:sha(ROOT/name) for name in protected}
for base in (CANDIDATE,IMPLEMENTATION):
    for p in base.rglob('*'):
        if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts:
            protected[str(p.relative_to(ROOT))]=sha(p)
for p in (ROOT/'depth_method/compat/isaaclab3_sim62').glob('*.py'):
    protected[str(p.relative_to(ROOT))]=sha(p)
protected['AGENTS.md']=sha(ROOT/'AGENTS.md')
protected['classroom_scene/current_evaluation.json']=sha(ROOT/'classroom_scene/current_evaluation.json')
write(OUT/'protected_before.json',protected)
(OUT/'AGENTS_before.md').write_bytes((ROOT/'AGENTS.md').read_bytes())
for name in ('runs/kitchen20_12/run_config.json','preflight/run_config.json'):
    p=OUT/name;job=read(p)
    job.update(gpu=4,shared_renderer=str(OUT/'shared_renderer'),
        renderer_process_ownership='one owned RTX service; independent PhysX with v26 direct faucet policy')
    write(p,job)
shutil.copy2(PRIOR/'camera_bootstrap.json',OUT/'camera_bootstrap.json')
(OUT/'run_single.py').write_text((PRIOR/'run_single.py').read_text().replace('v25','v26'))
tools=OUT/'audit_tools';tools.mkdir()
names=['validate_actual.py','validate_range.py','analyze_stop.py','analyze_near_field.py',
    'analyze_failure_chain.py','verify_v25.py','replay_v25_leases.py','score_v25.py',
    'route_provenance.py','summarize_routes.py','build_single_report.py',
    'workarea_provenance.py','v25_behavior.py','validate_report.js','progress_summary.py',
    'prepare_evidence.py','finalize_delivery.py','update_workspace_notes.py']
for name in names:
    text=(PRIOR/'audit_tools'/name).read_text().replace('v25','v26')
    text=text.replace('complete_candidate_engineering_checks=2523','complete_candidate_engineering_checks=2541')
    (tools/name.replace('v25','v26')).write_text(text)
write(OUT/'source_admission_before.json',dict(passed=True,source_files=521,
    source_manifest_sha256=sha(CANDIDATE/'source_sha256.json'),release_sha256=sha(CANDIDATE/'release.json'),
    gate_sha256=sha(OUT/'engineering/frozen_policy_gate.json'),protected_files=len(protected),
    source_archive_created_before_launch=True,formal_attempts=1,automatic_navigation_retries=0))
print(json.dumps(dict(passed=True,source_files=521,protected_files=len(protected),formal_attempts=1)))
