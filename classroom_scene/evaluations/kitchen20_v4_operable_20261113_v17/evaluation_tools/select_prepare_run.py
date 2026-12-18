"""Run one frozen candidate after its complete applicable engineering gate."""
from pathlib import Path
import hashlib,json,os,subprocess,time
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v17'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
began=time.monotonic()
while not (OUT/'engineering/engineering_gate.json').exists():
    if time.monotonic()-began>3600:raise TimeoutError('Complete checks not available')
    time.sleep(5)
gate=read(OUT/'engineering/engineering_gate.json');hashes=read(C/'source_sha256.json')
assert gate['synchronous_checks_passed'] and gate['all_tests_executed'] and gate['source_sha256']==hashes
assert gate['total']==len(read(C/'expected_test_cases.json'))
assert all(sha(C/'source'/n)==v for n,v in hashes.items())
(OUT/'parent_selection_before_transition.json').write_text(json.dumps(read(ROOT/'depth_method/v4_development_selection.json'),ensure_ascii=False,indent=2)+'\n')
(OUT/'scene_registration_before_transition.json').write_text(json.dumps(read(ROOT/'classroom_scene/current_evaluation.json'),ensure_ascii=False,indent=2)+'\n')
env=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
python=ROOT/'our_method/.venv/bin/python'
print('Full applicable checks passed; prepare explicit v17. Selected stable v16 is retained pending validation.',flush=True)
subprocess.run([str(python),str(C/'batch.py'),'--mode','prepare','--output',str(OUT)],cwd=ROOT,env=env,check=True)
subprocess.run([str(python),str(C/'gate_and_run.py'),'--output',str(OUT)],cwd=ROOT,env=env,check=True)
