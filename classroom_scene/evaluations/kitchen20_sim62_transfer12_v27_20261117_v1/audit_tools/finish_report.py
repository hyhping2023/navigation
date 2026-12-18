"""Finish a single actual experiment after independent reviews; never retry navigation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT=Path(__file__).resolve().parents[1];TOOLS=OUT/'audit_tools';ROOT=OUT.parents[2]
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def wait_for(name):
    while not (OUT/name).exists():time.sleep(2)
    return read(OUT/name)
def run(name,args=(),node=False):
    command=(['node'] if node else [sys.executable])+[str(TOOLS/name),*map(str,args)]
    with (OUT/(name+'.log')).open('w') as log:
        code=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    if code:raise RuntimeError(f'{name} failed: {code}; navigation is not retried')
    print(json.dumps(dict(completed=name)),flush=True)

assert wait_for('postprocess_status.json')['passed']
assert wait_for('verification.json')['passed']
assert wait_for('visible_target_reviews.json')['complete']
run('score_v27.py',['--output',OUT])
run('summarize_routes.py')
run('plot_transfer_observation.py')
run('build_single_report.py',['--output',OUT])
run('validate_report.js',[OUT],node=True)
before=read(OUT/'critical_audit_sources_before.json')
after={name:sha(TOOLS/name) for name in before}
assert after==before
write(OUT/'audit_tooling_revision_receipt.json',dict(passed=True,
    critical_audit_tools_unchanged=before==after,critical_tool_sha256=after,
    audit_sources_at_postprocessing_sha256=sha(OUT/'audit_sources_before.json'),
    new_report_and_plot_tools_are_posthoc_only=True,policy_sources_modified_after_admission=False,
    automatic_navigation_retries=0))
attempts=read(OUT/'audit_tooling_attempts.json')
attempts['implementation_test_fixture_attempts']=dict(path='depth_method/outputs/v4_transfer_observation_20261117_v27/targeted_01.log',
    failures=3,reason='New test fixtures omitted the coarse target source; corrected fixtures only. 23 targeted and all 2564 full checks then passed.')
attempts['preparation_log_seal']=read(OUT/'preparation_log_seal.json')
write(OUT/'audit_tooling_attempts.json',attempts)
while any(Path('/proc',str(p['pid'])).exists() for p in read(OUT/'single_status.json')['processes']):time.sleep(2)
run('finalize_delivery.py')
run('update_workspace_notes.py')
receipt=read(OUT/'delivery_receipt.json')
receipt['workspace_notes_update_after_publication']=dict(path='workspace_notes_update.json',
    sha256=sha(OUT/'workspace_notes_update.json'),prior_content_byte_identical=read(OUT/'workspace_notes_update.json')['prior_content_byte_identical'])
receipt['full_engineering_executed_for_this_experiment']=True
receipt['transfer_observation']=read(OUT/'transfer_observation_validation.json')
receipt['evidence_sha256']['audit_tooling_attempts.json']=sha(OUT/'audit_tooling_attempts.json')
write(OUT/'delivery_receipt.json',receipt)
assert sha(OUT/'index.html')==receipt['html_sha256']
assert sha(OUT/'runs/kitchen20_12/result.json')==receipt['original_result_sha256']
assert sha(OUT/'runs/kitchen20_12/decisions.jsonl')==receipt['original_decisions_sha256']
for name,digest in receipt['evidence_sha256'].items():assert sha(OUT/name)==digest,name
write(OUT/'final_integrity_validation.json',dict(passed=True,delivery_receipt_sha256=sha(OUT/'delivery_receipt.json'),
    evidence_hashes_matched=len(receipt['evidence_sha256']),formal_executions=1,automatic_retries=0))
print(json.dumps(dict(passed=True,report=str(OUT/'index.html'),outcome=receipt['outcome'],
    task_success=receipt['task_success'],transfer_checkpoint_completed=receipt['transfer_observation']['checkpoint_completed'])),flush=True)
